"""Utterance-quota replay on indexed registry shards."""

from __future__ import annotations

import csv
import io
import os
import random
from collections import defaultdict
from functools import partial
from itertools import chain
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import soundfile as sf
import soxr
import torch

from src.data.bucket_datamodule import BucketDataModule, _FluidPipeline, tile_to_min
from src.data.bucketing import bucket_index, collate_padded, crop_to_max

QUOTAS = {"legacy": 0.4, "new": 0.4, "short": 0.2}
LEGACY_SPOOF_SHARE = {"core:MLAAD_v6": 0.25, "asvspoof5": 0.25}
SHORT_BANDS = ((0.5, 1.0), (1.0, 1.5), (1.5, 2.0))


class Clip(NamedTuple):
    key: str
    corpus: str
    source: str
    shard: str
    offset: int
    size: int
    start_sample: int = 0
    end_sample: int | None = None


def _choose_clip(groups, legacy_spoof=False):
    if legacy_spoof:
        reserved = {key: weight for key, weight in LEGACY_SPOOF_SHARE.items() if key in groups}
        rest = len(groups) - len(reserved)
        other_share = (1 - sum(reserved.values())) / max(1, rest)
        corpus = random.choices(list(groups), [reserved.get(key, other_share) for key in groups], k=1)[0]
        sources = groups[corpus]
    else:
        sources = random.choice(list(groups.values()))
    return random.choice(random.choice(list(sources.values())))


def speech_crop(audio: np.ndarray, samples: int, sample_rate: int) -> np.ndarray:
    if len(audio) <= samples:
        return audio
    frame = sample_rate // 50
    energy = (audio[: len(audio) // frame * frame].reshape(-1, frame) ** 2).mean(axis=1)
    active = energy >= max(float(np.max(energy)) * 0.01, 1e-7)
    coverage = np.convolve(active.astype(np.int32), np.ones(samples // frame, dtype=np.int32), "valid")
    candidates = np.flatnonzero(coverage >= max(coverage) * 0.85)
    start = min(int(random.choice(candidates)) * frame, len(audio) - samples)
    return audio[start : start + samples]


class ReplayBatches:
    def __init__(self, path, boundaries, budget, sample_rate, min_len, augment, partial_index=None,
                 extra_indices=(), quotas=None, balance_alpha=None, balance_floor=1000):
        self.boundaries = boundaries
        self.budget = budget
        self.sr = sample_rate
        self.min_len = min_len
        self.augment = augment
        self.quotas = dict(quotas) if quotas else (
            {"legacy": 0.35, "new": 0.30, "short": 0.20, "partial": 0.15} if partial_index else QUOTAS)
        if abs(sum(self.quotas.values()) - 1) > 1e-6:
            raise ValueError(f"quotas must sum to 1: {self.quotas}")
        self.groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        with open(path, newline="") as handle, (
            open(partial_index, newline="") if partial_index else io.StringIO()
        ) as partial_handle:
            extra = [csv.DictReader(open(p, newline=""), delimiter="\t") for p in extra_indices]
            for row in chain(csv.DictReader(handle, delimiter="\t"),
                             csv.DictReader(partial_handle, delimiter="\t"), *extra):
                pool, lang, label = row["pool"], row["lang"], int(row["label"] == "bona")
                duration = float(row["duration"])
                n = min(max(min_len, round(duration * sample_rate)), boundaries[-1])
                buckets = ([i for i, (low, _) in enumerate(SHORT_BANDS) if duration >= low]
                           if pool == "short" else [bucket_index(n, boundaries)])
                clip = Clip(row["utt_id"], row["corpus"], row["source"], row["shard"],
                            int(row["offset"]), int(row["size"]),
                            int(row.get("start_sample") or 0), int(row["end_sample"]) if row.get("end_sample") else None)
                for bucket in buckets:
                    source = row["source"] if label == 0 or pool == "partial" else row["corpus"]
                    self.groups[pool, lang, bucket, label][clip.corpus][source].append(clip)
        # Plain dicts also work with a spawn-based DataLoader.
        self.groups = {key: dict(value) for key, value in self.groups.items()}
        # VeriSpoof-style balancing for the pools in balance_alpha: a group key (generator source for
        # spoof, corpus for bona fide) is drawn with total share ~ N^alpha, N = its utterances over all
        # buckets; keys under balance_floor keep their natural share so tiny sources are not replayed
        # hundreds of times. Within a bucket the key weight is n_bucket * N^(alpha-1).
        self.weighted = {}
        for pool, alpha in (balance_alpha or {}).items():
            totals = defaultdict(int)
            for (p, _, _, label), corpora in self.groups.items():
                if p == pool:
                    for sources in corpora.values():
                        for key, clips in sources.items():
                            totals[label, key] += len(clips)
            for gkey, corpora in self.groups.items():
                if gkey[0] != pool:
                    continue
                merged = defaultdict(list)
                for sources in corpora.values():
                    for key, clips in sources.items():
                        merged[key].extend(clips)
                keys = sorted(merged)
                weights = [len(merged[k]) * max(totals[gkey[3], k], balance_floor) ** (alpha - 1) for k in keys]
                self.weighted[gkey] = (keys, weights, [merged[k] for k in keys])
        self.available = {}
        for pool in self.quotas.keys() - {"short"}:
            counts = []
            for bucket in range(len(boundaries)):
                sizes = [sum(map(len, sources.values()))
                         for label in (0, 1)
                         for sources in self.groups.get((pool, "", bucket, label), {}).values()]
                if all((pool, "", bucket, label) in self.groups for label in (0, 1)):
                    counts.append((bucket, sum(sizes)))
            if not counts:
                raise ValueError(f"{pool}: no duration bucket contains both labels")
            self.available[pool] = tuple(zip(*counts))
        for lang in ("zh", "other"):
            for band in range(len(SHORT_BANDS)):
                for label in (0, 1):
                    if ("short", lang, band, label) not in self.groups:
                        raise ValueError(f"No short clips for {lang}, band {band}, label {label}")

    def __iter__(self):
        # Keep a small LRU of shard handles per DataLoader worker.
        opened = {}

        def read(clip):
            if clip.shard not in opened:
                if len(opened) == 48:
                    handle = opened.pop(next(iter(opened)))
                    handle.close()
                opened[clip.shard] = open(clip.shard, "rb")
            handle = opened.pop(clip.shard)
            opened[clip.shard] = handle
            raw = os.pread(handle.fileno(), clip.size, clip.offset)
            audio, rate = sf.read(io.BytesIO(raw), dtype="float32")
            if rate != self.sr or audio.ndim != 1:
                raise ValueError(f"{clip.key}: expected {self.sr} Hz mono")
            return audio[clip.start_sample : clip.end_sample]

        def pack(clip, audio, label, pool, lang="", bandwidth="native"):
            return {"wav": torch.from_numpy(audio.copy()), "label": label, "__key__": clip.key,
                    "corpus": clip.corpus, "pilot_pool": pool, "pilot_lang": lang,
                    "pilot_bandwidth": bandwidth, "pilot_source": clip.source}

        emitted = dict.fromkeys(self.quotas, 0)
        total = 0
        try:
            while True:
                # Serve the pool furthest below its quota in utterances, including the
                # different batch sizes produced by the duration buckets.
                pool = min(self.quotas, key=lambda key: emitted[key] - self.quotas[key] * total)
                batch = []
                if pool == "short":
                    bucket = random.randrange(len(SHORT_BANDS))
                    low, high = SHORT_BANDS[bucket]
                    per_cell = min(10, self.budget // int(high * self.sr) // 8)
                    if per_cell < 1:
                        raise ValueError("short batch needs a budget of at least 16 padded seconds")
                    for lang in ("zh", "other"):
                        for label in (0, 1):
                            groups = self.groups[pool, lang, bucket, label]
                            for _ in range(per_cell):
                                clip = _choose_clip(groups)
                                length = random.randint(round(low * self.sr), round(high * self.sr))
                                audio = speech_crop(read(clip), length, self.sr)
                                narrow = soxr.resample(soxr.resample(audio, self.sr, 8000), 8000, self.sr)
                                batch.extend((pack(clip, audio, label, pool, lang, "16k"),
                                              pack(clip, narrow[:len(audio)], label, pool, lang, "8k_sim")))
                else:
                    buckets, weights = self.available[pool]
                    bucket = random.choices(buckets, weights=weights, k=1)[0]
                    ceiling = self.boundaries[bucket]
                    for label in (0, 1):
                        groups = self.groups[pool, "", bucket, label]
                        for _ in range(self.budget // ceiling // 2):
                            if (pool, "", bucket, label) in self.weighted:
                                keys, weights, lists = self.weighted[pool, "", bucket, label]
                                clip = random.choice(random.choices(lists, weights, k=1)[0])
                            else:
                                clip = _choose_clip(groups, legacy_spoof=pool == "legacy" and label == 0)
                            sample = pack(clip, read(clip), label, pool)
                            sample["wav"] = crop_to_max(tile_to_min(sample["wav"], self.min_len), ceiling, True)
                            # Half of the PartialSpoof views retain the original channel and edit cues.
                            if self.augment and (pool != "partial" or random.random() < 0.5):
                                sample = self.augment(sample)
                            batch.append(sample)
                random.shuffle(batch)
                emitted[pool] += len(batch)
                total += len(batch)
                yield collate_padded(batch, self.boundaries)
        finally:
            for handle in opened.values():
                handle.close()


class ReplayPilotDataModule(BucketDataModule):
    def __init__(self, replay_index: str, partial_index: str | None = None,
                 extra_indices: list | None = None, quotas: dict | None = None,
                 balance_alpha: dict | None = None, balance_floor: int = 1000, **kwargs):
        super().__init__(**kwargs)
        self.replay_index = replay_index
        self.partial_index = partial_index
        self.extra_indices = list(extra_indices or [])
        self.quotas = dict(quotas) if quotas else None
        self.balance_alpha = dict(balance_alpha) if balance_alpha else None
        self.balance_floor = balance_floor

    def train_dataloader(self):
        from src.data.dataset_optimized import _make_augment_map

        args = SimpleNamespace(**dict(self.hparams.augmentation_args or {}))
        methods = self.hparams.augmentation_methods
        augment = _make_augment_map(list(methods), args, self.hparams.sample_rate) if methods else None
        batches = ReplayBatches(self.replay_index, self.boundaries, self.max_batch_samples,
                                self.hparams.sample_rate, self.min_len, augment, self.partial_index,
                                self.extra_indices, self.quotas, self.balance_alpha, self.balance_floor)
        return self._loader(_FluidPipeline(partial(iter, batches))).with_epoch(int(self.hparams.train_epoch_batches))
