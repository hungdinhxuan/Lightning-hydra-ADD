"""Tests for the class-balanced replay sampler and the partitioned validation split."""

import sys
from collections import Counter
from pathlib import Path

import pytest
from omegaconf import OmegaConf

# src/core_scripts uses absolute `core_scripts.*` imports internally, so `src` itself has to be
# importable, the same way the Hydra entry points bootstrap it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from src.data.replay_multiview_datamodule import ReplayDataModule, ReplaySampler


class FakeReplayDataset:
    """Only the attributes ReplaySampler reads, so the test needs no audio."""

    def __init__(self, novel_size=3249, replay_spoof=191097, replay_bona=243019):
        self.novel_list_IDs = list(range(novel_size))
        self.replay_list_IDs = list(range(replay_spoof + replay_bona))
        self.replay_indices_by_class = {
            0: list(range(replay_spoof)),
            1: list(range(replay_spoof, replay_spoof + replay_bona)),
        }
        self.novel_ratio = 0.5
        self.replay_ratio = 0.5


QUOTA = {"novel": 2, "replay_spoof": 6, "replay_bona": 8}


def classify(dataset, source, index):
    if source == "novel":
        return "novel"
    return "replay_bona" if index in set(dataset.replay_indices_by_class[1]) else "replay_spoof"


def test_quota_sampler_batch_composition_is_exact():
    dataset = FakeReplayDataset()
    sampler = ReplaySampler(dataset, batch_size=16, steps_per_epoch=100, batch_quota=QUOTA)

    bona_pool = set(dataset.replay_indices_by_class[1])
    totals = Counter()
    for batch in sampler:
        assert len(batch) == 16
        counts = Counter()
        for source, index in batch:
            if source == "novel":
                counts["novel"] += 1
            else:
                counts["replay_bona" if index in bona_pool else "replay_spoof"] += 1
        assert counts == Counter(QUOTA), counts
        totals += counts

    # 8 spoof (2 novel + 6 replay) against 8 replay bona fide: an even class split, which the
    # source-only sampler could not give because the novel half is spoof-only.
    spoof = totals["novel"] + totals["replay_spoof"]
    assert spoof == totals["replay_bona"]
    assert spoof / (spoof + totals["replay_bona"]) == pytest.approx(0.5, abs=0.02)


def test_quota_sampler_epoch_length_is_fixed_steps():
    dataset = FakeReplayDataset()
    sampler = ReplaySampler(dataset, batch_size=16, steps_per_epoch=2000, batch_quota=QUOTA)
    assert len(sampler) == 2000
    assert sum(1 for _ in sampler) == 2000


def test_quota_must_match_batch_size():
    dataset = FakeReplayDataset()
    with pytest.raises(ValueError, match="batch_quota sums to"):
        ReplaySampler(dataset, batch_size=32, steps_per_epoch=10, batch_quota=QUOTA)


def test_quota_requires_steps_per_epoch():
    dataset = FakeReplayDataset()
    with pytest.raises(ValueError, match="steps_per_epoch"):
        ReplaySampler(dataset, batch_size=16, batch_quota=QUOTA)


def test_ratio_mode_still_walks_the_novel_set_once():
    dataset = FakeReplayDataset(novel_size=64)
    sampler = ReplaySampler(dataset, batch_size=16)
    batches = list(sampler)
    assert len(batches) == len(sampler) == 8  # 64 novel / 8 novel-per-batch
    assert sum(source == "novel" for batch in batches for source, _ in batch) == 64


def _datamodule():
    args = OmegaConf.create(
        {
            "views": [1, 2, 3, 4],
            "wav_samp_rate": 16000,
            "padding_type": "repeat",
            "random_start": True,
            "augmentation_methods": ["RawBoost12"],
            "view_padding_configs": {
                str(view): {"padding_type": "repeat", "random_start": True} for view in range(1, 5)
            },
        }
    )
    return ReplayDataModule(args=args, val_replay_subsample=5, val_seed=1234)


def test_val_partitions_split_by_source_and_class():
    module = _datamodule()
    novel_files = [f"n{i}" for i in range(4)]
    novel_labels = {utt: 0 for utt in novel_files}
    replay_files = [f"r{i}" for i in range(20)]
    replay_labels = {utt: (0 if i < 10 else 1) for i, utt in enumerate(replay_files)}

    partitions = module._build_val_partitions(novel_files, novel_labels, replay_files, replay_labels)
    names = [name for name, _, _ in partitions]

    # novel_bona is dropped because the novel protocol is spoof-only.
    assert names == ["novel_spoof", "replay_spoof", "replay_bona"]
    sizes = {name: len(files) for name, files, _ in partitions}
    assert sizes == {"novel_spoof": 4, "replay_spoof": 5, "replay_bona": 5}
    for _, files, labels in partitions:
        assert set(labels) == set(files)


def test_val_partition_subsample_is_stable_across_calls():
    novel_files = [f"n{i}" for i in range(4)]
    novel_labels = {utt: 0 for utt in novel_files}
    replay_files = [f"r{i}" for i in range(20)]
    replay_labels = {utt: (0 if i < 10 else 1) for i, utt in enumerate(replay_files)}

    first = _datamodule()._build_val_partitions(novel_files, novel_labels, replay_files, replay_labels)
    second = _datamodule()._build_val_partitions(novel_files, novel_labels, replay_files, replay_labels)
    assert [files for _, files, _ in first] == [files for _, files, _ in second]
