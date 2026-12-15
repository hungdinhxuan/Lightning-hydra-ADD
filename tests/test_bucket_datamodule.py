import io
import json
import random

import numpy as np
import pytest
import soundfile as sf
import torch
import webdataset as wds

from src.data.bucket_datamodule import BucketDataModule

SR = 8000


def _write_shards(root, n=24, n_shards=3, seed=0):
    rng = np.random.default_rng(seed)
    labels = ["bona", "spoof", "bonafide"]
    pattern = str(root / "train-%06d.tar")
    per_shard = n // n_shards
    with wds.ShardWriter(pattern, maxcount=per_shard) as sink:
        for i in range(n):
            n_samples = int(rng.integers(SR // 4, 3 * SR))  # 0.25 s .. 3 s
            buf = io.BytesIO()
            sf.write(buf, rng.standard_normal(n_samples).astype(np.float32) * 0.1, SR, format="FLAC")
            meta = {"utt_id": f"utt{i:03d}", "label": labels[i % 3], "duration": n_samples / SR}
            sink.write({"__key__": f"utt{i:03d}", "flac": buf.getvalue(), "json": json.dumps(meta).encode()})
    shards = sorted(root.glob("train-*.tar"))
    (root / "shards.txt").write_text("\n".join(p.name for p in shards) + "\n")
    return n


def make_dm(root, **overrides):
    kwargs = dict(
        train_shards=str(root / "shards.txt"),
        val_shards=str(root / "shards.txt"),
        test_shards=str(root / "shards.txt"),
        shard_root=str(root),
        sample_rate=SR,
        bucket_boundaries_sec=[1.0, 2.0, 3.0],
        max_batch_seconds=6.0,
        queue_cap=4,
        sample_shuffle=0,
        train_epoch_batches=40,
        num_workers=0,
    )
    kwargs.update(overrides)
    dm = BucketDataModule(**kwargs)
    dm.setup("fit")
    return dm


@pytest.fixture
def shard_dir(tmp_path):
    _write_shards(tmp_path)
    return tmp_path


def test_train_stream_is_infinite_and_sized_by_epoch_batches(shard_dir):
    dm = make_dm(shard_dir)
    batches = list(dm.train_dataloader())
    assert len(batches) == 40  # 24 utterances cannot fill 40 balanced batches without resampling


def test_train_batches_are_bucket_padded_and_label_balanced(shard_dir):
    dm = make_dm(shard_dir)
    for wav, lengths, labels, keys, _ in dm.train_dataloader():
        assert wav.shape[1] in {SR, 2 * SR, 3 * SR}
        assert int(lengths.max()) <= wav.shape[1]
        assert int((labels == 1).sum()) == int((labels == 0).sum())
        assert len(keys) == wav.shape[0]


def test_val_covers_every_utterance_exactly_once(shard_dir):
    dm = make_dm(shard_dir)
    keys = [k for _, _, _, batch_keys, _ in dm.val_dataloader() for k in batch_keys]
    assert sorted(keys) == [f"utt{i:03d}" for i in range(24)]


def test_labels_map_bona_and_bonafide_to_one(shard_dir):
    dm = make_dm(shard_dir)
    seen = {}
    for _, _, labels, keys, _ in dm.val_dataloader():
        seen.update(zip(keys, labels.tolist()))
    assert seen["utt000"] == 1 and seen["utt001"] == 0 and seen["utt002"] == 1


def test_test_loader_yields_unpadded_single_utterances(shard_dir):
    dm = make_dm(shard_dir)
    dm.setup("test")
    items = list(dm.test_dataloader())
    assert len(items) == 24
    wav, keys = items[0]
    assert wav.ndim == 2 and wav.shape[0] == 1
    assert keys[0].startswith("utt")


def test_long_training_audio_is_cropped_to_largest_bucket(shard_dir):
    dm = make_dm(shard_dir, bucket_boundaries_sec=[0.5, 1.0], max_batch_seconds=2.0)
    for wav, lengths, _, _, _ in dm.train_dataloader():
        assert wav.shape[1] <= SR


def test_audio_too_short_for_one_xlsr_frame_is_tiled(tmp_path):
    buf = io.BytesIO()
    sf.write(buf, np.ones(100, dtype=np.float32) * 0.1, SR, format="FLAC")
    with wds.TarWriter(str(tmp_path / "train-000000.tar")) as sink:
        meta = {"utt_id": "tiny", "label": "spoof"}
        sink.write({"__key__": "tiny", "flac": buf.getvalue(), "json": json.dumps(meta).encode()})
    (tmp_path / "shards.txt").write_text("train-000000.tar\n")
    dm = make_dm(tmp_path)
    (wav, keys), = list(dm.test_dataloader())
    assert wav.shape[1] >= 400


def test_train_stream_runs_under_multi_rank_env(shard_dir, monkeypatch):
    # webdataset reads RANK/WORLD_SIZE from the env when torch.distributed is not
    # initialised; its default nodesplitter refuses to run with world_size > 1.
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "3")
    dm = make_dm(shard_dir, train_epoch_batches=5)
    assert len(list(dm.train_dataloader())) == 5


def test_train_stream_applies_augmentation_from_struct_config(shard_dir):
    from omegaconf import OmegaConf

    # fixture audio is 8 kHz, so keep RawBoost's notch filters below its 4 kHz Nyquist
    args = OmegaConf.create(dict(online_aug=True, aug_dir="/nonexistent", nBands=5, minF=20, maxF=3000, minBW=100,
                                 maxBW=500, minCoeff=10, maxCoeff=100, minG=0, maxG=0, minBiasLinNonLin=5,
                                 maxBiasLinNonLin=20, N_f=5, P=10, g_sd=2, SNRmin=10, SNRmax=40))
    OmegaConf.set_struct(args, True)  # as Hydra hands it over
    dm = make_dm(shard_dir, augmentation_methods=["RawBoost12", "none"], augmentation_args=args)
    it = iter(dm.train_dataloader())
    for _ in range(5):
        wav, lengths, labels, _, meta = next(it)
        assert torch.isfinite(wav).all()
        assert set(meta["aug"]) <= {"RawBoost12", "none"} and None not in meta["aug"]
        assert wav.shape[0] == lengths.shape[0] == labels.shape[0]


def test_workers_run_single_threaded_blas():
    from src.data.bucket_datamodule import _init_worker
    from threadpoolctl import threadpool_info, threadpool_limits

    with threadpool_limits():  # restore the caller's pools afterwards
        _init_worker(0)
        assert all(p["num_threads"] == 1 for p in threadpool_info())


def test_worker_random_streams_differ_across_ranks():
    """Same seed_everything seed on every rank: worker k must still draw different augmentation
    randomness on each rank (it drew identical python/numpy/torch streams before)."""
    import random

    from threadpoolctl import threadpool_limits

    from src.data.bucket_datamodule import _init_worker

    def draws(rank, worker=0):
        torch.manual_seed(1234 + worker)  # what torch sets in worker k: base_seed + k, same on every rank
        with threadpool_limits():
            _init_worker(worker, rank=rank)
        return random.random(), float(np.random.rand()), float(torch.rand(1))

    assert draws(0) == draws(0)  # deterministic per (seed, rank, worker)
    a, b = draws(0), draws(1)
    assert all(x != y for x, y in zip(a, b))
    assert draws(0, worker=1) != a


def _write_corpus_shards(root, name, label, n_shards, per_shard, seconds=1.5, sr=SR):
    """Single-corpus, single-label shards, as registry v6 builds them per storage host."""
    for k in range(n_shards):
        with wds.TarWriter(str(root / f"{name}-{k:03d}.tar")) as sink:
            for i in range(per_shard):
                buf = io.BytesIO()
                sf.write(buf, np.random.default_rng(i).standard_normal(int(seconds * sr)).astype(np.float32) * 0.1,
                         sr, format="FLAC")
                key = f"{name}{k}_{i:03d}"
                meta = {"utt_id": key, "label": label, "group": name}
                sink.write({"__key__": key, "flac": buf.getvalue(), "json": json.dumps(meta).encode()})
    return [f"{name}-{k:03d}.tar" for k in range(n_shards)]


@pytest.fixture
def host_clustered(tmp_path):
    names = (_write_corpus_shards(tmp_path, "mls", "bona", 3, 60)
             + _write_corpus_shards(tmp_path, "vox", "bona", 3, 60)
             + _write_corpus_shards(tmp_path, "tts", "spoof", 6, 60))
    (tmp_path / "shards.txt").write_text("\n".join(names) + "\n")
    return tmp_path


def _corpus_mix(dm, n_batches):
    per_batch = []
    it = iter(dm.train_dataloader())
    for _ in range(n_batches):
        per_batch.append(set(next(it)[4]["corpus"]))
    return per_batch


def test_interleaving_shards_mixes_corpora_within_batches(host_clustered):
    common = dict(bucket_boundaries_sec=[2.0], max_batch_seconds=24.0, queue_cap=64, train_epoch_batches=10_000)
    random.seed(0)
    single = _corpus_mix(make_dm(host_clustered, **common), 60)
    random.seed(0)
    mixed = _corpus_mix(make_dm(host_clustered, shard_interleave=8, **common), 60)
    both = lambda batches: np.mean([{"mls", "vox"} <= c for c in batches])  # noqa: E731
    # one shard at a time: batches pair one bona corpus with the spoof corpus (except at shard switches)
    assert both(single) < 0.2
    # 8 shards at a time: both bona corpora show up together in most batches
    assert both(mixed) > 0.5


def test_corpus_comes_from_group_then_source_dataset_then_core_path():
    from src.data.bucket_datamodule import corpus_of

    assert corpus_of({"group": "core:MLAAD_v6", "source_dataset": "dsd_pool_development"}) == "core:MLAAD_v6"
    assert corpus_of({"source_dataset": "dec2026_cors"}) == "cors"
    assert corpus_of({"source_dataset": "dsd_pool_development",
                      "raw_path": "raw_data/development/FEB_dataset/x/y.wav"}) == "core:FEB_dataset"
    assert corpus_of({}) == "unknown"


def test_val_crop_is_deterministic(tmp_path):
    _write_corpus_shards(tmp_path, "long", "bona", 1, 4, seconds=3.0)
    (tmp_path / "shards.txt").write_text("long-000.tar\n")
    dm = make_dm(tmp_path, bucket_boundaries_sec=[1.0], max_batch_seconds=4.0)
    first = torch.cat([b[0] for b in dm.val_dataloader()])
    second = torch.cat([b[0] for b in dm.val_dataloader()])
    torch.testing.assert_close(first, second)


def test_val_mode_switches_between_fast_subset_and_full_dev(shard_dir):
    names = (shard_dir / "shards.txt").read_text().split()
    (shard_dir / "fast.txt").write_text(names[0] + "\n")
    dm = make_dm(shard_dir, fast_val_shards=str(shard_dir / "fast.txt"))
    loader = dm.val_dataloader()
    count = lambda: sum(len(b[3]) for b in loader)  # noqa: E731
    dm.val_mode = "fast"
    assert count() == 8
    dm.val_mode = "full"
    assert count() == 24
    dm.val_mode = "fast"
    assert count() == 8


def test_fewer_val_shards_than_ranks_is_refused(shard_dir):
    class _Trainer:
        world_size = 4

    dm = make_dm(shard_dir)
    dm.trainer = _Trainer()
    with pytest.raises(ValueError, match="every rank needs at least one shard"):
        dm.val_dataloader()
