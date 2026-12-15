"""Padding invariance of gradients and DDP correctness of training and validation metrics.

Distributed cases run 2 CPU processes on gloo, so they need no GPU.
"""

import os
import socket
from functools import partial

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from src.models.components.xlsr_hf_conformertcm import Model
from src.models.xlsr_hf_conformertcm_module import gather_records, summarize_validation
from test_xlsr_hf_conformertcm import CONFORMER, _pad_with_noise, tiny_w2v_config


def _model():
    torch.manual_seed(0)
    return Model(CONFORMER, frontend={"config": tiny_w2v_config()})


def _grads(model):
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def test_gradients_ignore_padding_and_batch_neighbours():
    """d loss(sample b) / d theta is the same alone and inside a padded batch."""
    model = _model().train()
    a, b = torch.randn(16000), torch.randn(6000)
    target = torch.tensor([0])

    model.zero_grad()
    F.cross_entropy(model(b.unsqueeze(0)), target).backward()
    alone = _grads(model)

    model.zero_grad()
    wav, lengths = _pad_with_noise([a, b])  # b is padded with garbage up to len(a)
    F.cross_entropy(model(wav, lengths)[1:], target).backward()
    batched = _grads(model)

    assert alone.keys() == batched.keys()
    for name in alone:
        torch.testing.assert_close(batched[name], alone[name], atol=2e-5, rtol=1e-3, msg=name)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _init(rank, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=2)


def _rank_batch(rank):
    """Different batch sizes and padded lengths per rank, as bucketing produces."""
    g = torch.Generator().manual_seed(100 + rank)
    lens = [16000, 9000, 4000] if rank == 0 else [6000]
    waves = [torch.randn(n, generator=g) for n in lens]
    wav, lengths = _pad_with_noise(waves)
    labels = torch.tensor([0, 1, 1] if rank == 0 else [0])
    return wav, lengths, labels


def _ddp_worker(rank, port, out_dir):
    _init(rank, port)
    model = DDP(_model().train(), broadcast_buffers=False)
    wav, lengths, labels = _rank_batch(rank)
    F.cross_entropy(model(wav, lengths), labels).backward()  # per-rank batch mean, as in training
    if rank == 0:
        torch.save(_grads(model.module), os.path.join(out_dir, "ddp.pt"))
    dist.destroy_process_group()


def test_ddp_gradient_is_mean_of_per_rank_batch_mean_gradients(tmp_path):
    mp.spawn(_ddp_worker, args=(_free_port(), str(tmp_path)), nprocs=2, join=True)
    ddp = torch.load(tmp_path / "ddp.pt")

    model = _model().train()
    ref = None
    for rank in range(2):
        model.zero_grad()
        wav, lengths, labels = _rank_batch(rank)
        F.cross_entropy(model(wav, lengths), labels).backward()
        g = _grads(model)
        ref = g if ref is None else {k: (ref[k] + g[k]) for k in g}
    for name, value in ref.items():
        torch.testing.assert_close(ddp[name], value / 2, atol=2e-5, rtol=1e-3, msg=name)


def _records(rng, n, offset):
    label = rng.integers(0, 2, n)
    return {
        "score": (rng.normal(0, 1, n) + 2 * label).astype(np.float32),
        "label": label,
        "loss": rng.random(n).astype(np.float32),
        "corpus": np.asarray(rng.choice(["a", "b", "c"], n), dtype=object),
        "key": np.asarray([f"k{offset + i}" for i in range(n)], dtype=object),
    }


def _metric_worker(rank, port, out_dir):
    _init(rank, port)
    rng = np.random.default_rng(rank)
    local = _records(rng, 700 if rank == 0 else 300, offset=rank * 10_000)  # uneven shards
    summary = summarize_validation(gather_records(local))
    torch.save(summary, os.path.join(out_dir, f"summary{rank}.pt"))
    dist.destroy_process_group()


def test_validation_metrics_gathered_across_ranks_equal_single_process(tmp_path):
    mp.spawn(_metric_worker, args=(_free_port(), str(tmp_path)), nprocs=2, join=True)
    s0, s1 = torch.load(tmp_path / "summary0.pt"), torch.load(tmp_path / "summary1.pt")
    parts = [_records(np.random.default_rng(r), 700 if r == 0 else 300, offset=r * 10_000) for r in range(2)]
    ref = summarize_validation({k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
    assert s0 == s1  # every rank logs the same numbers
    assert s0.keys() == ref.keys()
    for k in ref:
        assert s0[k] == pytest.approx(ref[k], nan_ok=True), k
    assert s0["n_samples"] == 1000 and s0["n_duplicate_keys"] == 0


def _utterance_loss(logits, labels, norm):
    from test_dec2026_audit import make_module

    return make_module(loss_normalization="utterance", loss_utterance_norm=norm)._loss(logits, labels)


def _ddp_utt_worker(rank, port, out_dir):
    _init(rank, port)
    model = DDP(_model().train(), broadcast_buffers=False)
    wav, lengths, labels = _rank_batch(rank)  # 3 utterances on rank 0, 1 on rank 1
    _utterance_loss(model(wav, lengths), labels, norm=2.0).backward()
    if rank == 0:
        torch.save(_grads(model.module), os.path.join(out_dir, "ddp_utt.pt"))
    dist.destroy_process_group()


def test_ddp_utterance_loss_gradient_weighs_every_utterance_equally_across_ranks(tmp_path):
    """loss_normalization=utterance: DDP gradient = sum over all ranks' utterances of grad CE,
    divided by world * norm -- the lone utterance on rank 1 weighs the same as each of rank 0's
    three (under batch_mean it weighs 3x as much)."""
    mp.spawn(_ddp_utt_worker, args=(_free_port(), str(tmp_path)), nprocs=2, join=True)
    ddp = torch.load(tmp_path / "ddp_utt.pt")
    model = _model().train()
    model.zero_grad()
    for rank in range(2):
        wav, lengths, labels = _rank_batch(rank)
        F.cross_entropy(model(wav, lengths), labels, reduction="sum").backward()
    for name, value in _grads(model).items():
        torch.testing.assert_close(ddp[name], value / (2 * 2.0), atol=2e-5, rtol=1e-3, msg=name)
