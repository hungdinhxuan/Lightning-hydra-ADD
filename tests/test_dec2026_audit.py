"""Pre-production audit of the Dec-2026 stack: loss normalisation, stateful buffers, short/long
audio, LR schedule, gradient telemetry, checkpoint state and augmentation label independence."""

import random
import types
from functools import partial

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import get_cosine_with_min_lr_schedule_with_warmup

from src.data.bucket_datamodule import _crop, tile_to_min
from src.data.dataset_optimized import _make_augment_map
from src.models.xlsr_hf_conformertcm_module import XLSRHFConformerTCMLitModule
from test_xlsr_hf_conformertcm import CONFORMER, _pad_with_noise, tiny_w2v_config


def make_module(**kwargs):
    return XLSRHFConformerTCMLitModule(
        optimizer=partial(torch.optim.AdamW, lr=1e-3),
        scheduler=partial(get_cosine_with_min_lr_schedule_with_warmup, num_warmup_steps=10,
                          num_training_steps=100, min_lr_rate=0.1),
        args={"conformer": CONFORMER, "frontend": {"config": tiny_w2v_config()}},
        **kwargs,
    )


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


# ---- loss normalisation ------------------------------------------------------------------------

def _batch(n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 2, generator=g), torch.randint(0, 2, (n,), generator=g)


def test_utterance_loss_is_sum_over_constant_and_batch_mean_is_unchanged():
    logits, y = _batch(7, 0)
    utt = make_module(loss_normalization="utterance", loss_utterance_norm=40)
    old = make_module()
    torch.testing.assert_close(utt._loss(logits, y), F.cross_entropy(logits, y, reduction="sum") / 40)
    torch.testing.assert_close(old._loss(logits, y), F.cross_entropy(logits, y))
    # equal class weights do not change the utterance objective's scale
    w = make_module(loss_normalization="utterance", loss_utterance_norm=40, cross_entropy_weight=[0.5, 0.5])
    torch.testing.assert_close(w._loss(logits, y), utt._loss(logits, y))


def test_utterance_loss_weighs_every_utterance_equally_across_batches_of_any_size():
    """Two steps with 4 and 40 utterances: per-utterance gradient weight is identical under
    `utterance`, and differs 10x under `batch_mean` (the duration weighting)."""
    def weight_per_utt(module, n):
        logits, y = _batch(n, n)
        logits.requires_grad_(True)
        module._loss(logits, y).backward()
        # d loss / d logit of one utterance, relative to its own CE gradient
        ref = torch.autograd.grad(F.cross_entropy(logits[:1], y[:1], reduction="sum"), logits)[0][0]
        return float(logits.grad[0].norm() / ref.norm())

    utt = make_module(loss_normalization="utterance", loss_utterance_norm=40)
    old = make_module()
    assert weight_per_utt(utt, 4) == pytest.approx(weight_per_utt(utt, 40))
    assert weight_per_utt(old, 4) == pytest.approx(10 * weight_per_utt(old, 40))


# ---- stateful buffers, CLS pooling, short / long audio ----------------------------------------

def test_model_has_no_batchnorm_and_no_buffer_changes_in_training():
    """broadcast_buffers=false and sync_batchnorm=false are only safe if no buffer evolves."""
    module = make_module(loss_normalization="utterance", loss_utterance_norm=4)
    net = module.net.train()
    assert not [m for m in net.modules() if isinstance(m, torch.nn.modules.batchnorm._NormBase)]
    before = {n: b.clone() for n, b in net.named_buffers()}
    assert set(before) == {"backend.positional_emb"}  # constant sinusoid table, non-persistent
    wav, lengths = _pad_with_noise([torch.randn(16000), torch.randn(5000)])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
    for _ in range(2):
        opt.zero_grad()
        module._loss(net(wav, lengths), torch.tensor([0, 1])).backward()
        opt.step()
    for n, b in net.named_buffers():
        torch.testing.assert_close(b, before[n], rtol=0, atol=0, msg=n)


def test_first_pooling_reads_the_class_token_and_ignores_padding_in_eval():
    net = make_module().net.eval()
    a, b = torch.randn(16000), torch.randn(4800)
    with torch.no_grad():
        alone = net(b.unsqueeze(0))
        wav, lengths = _pad_with_noise([a, b])
        batched = net(wav, lengths)[1:]
        emb = net(wav, lengths, last_emb=True)
        # the class token is position 0 of the backend sequence: pooling = x[:, 0]
        torch.testing.assert_close(net.backend.fc5(emb), net(wav, lengths))
    torch.testing.assert_close(batched, alone, atol=2e-5, rtol=1e-4)


def test_short_audio_is_tiled_to_the_minimum_and_long_audio_head_cropped_for_validation():
    min_len = 1600  # min_duration_sec 0.1 (XLS-R needs >= 400 samples for one frame)
    short = torch.arange(1, 301, dtype=torch.float32)
    tiled = tile_to_min(short, min_len)
    assert tiled.shape == (min_len,) and torch.equal(tiled[300:600], short)
    net = make_module().net.eval()
    with torch.no_grad():
        assert torch.isfinite(net(tiled.unsqueeze(0) / 300)).all()
    long = torch.arange(20 * 16000, dtype=torch.float32)
    val = _crop({"wav": long.clone()}, 16 * 16000, random_start=False)["wav"]
    assert torch.equal(val, long[: 16 * 16000])  # validation scores the first 16 s
    random.seed(0)
    train = _crop({"wav": long.clone()}, 16 * 16000, random_start=True)["wav"]
    assert train.shape == (16 * 16000,) and train[0] > 0


# ---- LR schedule -------------------------------------------------------------------------------

def test_cosine_decays_to_min_lr_ratio_per_group_and_steps_per_optimizer_step():
    module = make_module(frontend_lr_scale=0.2)
    conf = module.configure_optimizers()
    opt, sched = conf["optimizer"], conf["lr_scheduler"]["scheduler"]
    assert conf["lr_scheduler"]["interval"] == "step"
    peaks = [g["initial_lr"] for g in opt.param_groups]
    lrs = []
    for _ in range(100):
        opt.step()
        sched.step()
        lrs.append([g["lr"] for g in opt.param_groups])
    lrs = np.asarray(lrs)
    assert lrs[9] == pytest.approx(peaks)  # warmup ends at step 10
    assert lrs[-1] == pytest.approx([0.1 * p for p in peaks])  # floor = 10% of each group's peak
    assert (np.diff(lrs[10:, 0]) <= 1e-12).all()


# ---- gradient telemetry ------------------------------------------------------------------------

def test_telemetry_counts_clipped_and_nonfinite_gradient_steps():
    from src.callbacks.dec2026 import TrainingTelemetry

    cb = TrainingTelemetry()
    p = torch.nn.Parameter(torch.zeros(3))
    pl_module = types.SimpleNamespace(parameters=lambda: [p])
    trainer = types.SimpleNamespace(gradient_clip_val=1.0)
    for g in ([0.1, 0.0, 0.0], [3.0, 4.0, 0.0], [float("nan"), 0.0, 0.0], [0.0, 2.0, 0.0]):
        p.grad = torch.tensor(g)
        cb.on_before_optimizer_step(trainer, pl_module, None)
    total, peak, clipped, nonfinite = cb._grad.tolist()
    assert cb._grad_steps == 4 and nonfinite == 1 and clipped == 2  # norms 0.1, 5, nan, 2
    assert peak == pytest.approx(5.0) and total == pytest.approx(7.1)


# ---- augmentation is label-independent ---------------------------------------------------------

def test_augmentation_choice_does_not_depend_on_the_label():
    from test_augment_map_shards import RAWBOOST_ARGS

    args = types.SimpleNamespace(online_aug=True, aug_dir="/nonexistent", **RAWBOOST_ARGS)
    methods = ["none", "RawBoostdf", "RawBoost12"]
    aug = _make_augment_map(methods, args, 16000)
    random.seed(0)
    counts = {0: {m: 0 for m in methods}, 1: {m: 0 for m in methods}}
    for i in range(3000):
        label = i % 2
        s = aug({"__key__": f"u{i}", "wav": torch.randn(1600) * 0.05, "sample_rate": 16000, "label": label})
        counts[label][s["aug"]] += 1
    for label in (0, 1):
        shares = np.array(list(counts[label].values())) / 1500
        assert np.abs(shares - 1 / 3).max() < 0.05, counts


# ---- collectives are issued on every rank ------------------------------------------------------

def test_telemetry_train_end_issues_the_same_collectives_on_every_rank(tmp_path):
    """`trainer.log_dir` broadcasts. Evaluated on rank 0 only, it put rank 0 one collective ahead of
    rank 1, so the post-training `trainer.validate` deadlocked (rank 0 in a barrier, rank 1 in a
    ModelCheckpoint broadcast) and rank 1 received the log dir as the averaged checkpoint path."""
    from src.callbacks.dec2026 import TrainingTelemetry

    calls = {}
    for rank in (0, 1):
        n = []
        strategy = types.SimpleNamespace(broadcast=lambda obj, n=n: n.append(obj) or obj)
        trainer = type("T", (), {"log_dir": property(lambda t: t.strategy.broadcast(str(tmp_path)))})()
        trainer.__dict__.update(is_global_zero=rank == 0, world_size=1, strategy=strategy,
                                default_root_dir=str(tmp_path))
        TrainingTelemetry().on_train_end(trainer, None)
        calls[rank] = len(n)
    assert calls[0] == calls[1] == 1
    assert (tmp_path / "sampling_counts.json").exists()
