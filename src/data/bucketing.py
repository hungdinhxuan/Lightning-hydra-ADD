"""Duration bucketing for full-length training.

Batches are formed per duration bucket and padded up to the bucket ceiling, so
the model only ever sees ``len(boundaries)`` distinct time lengths (friendly to
``torch.compile``) and the padding waste is bounded by the bucket width.

In balanced mode each batch holds equal bona fide / spoof counts *inside one
bucket*, so duration cannot act as a label shortcut. A label that keeps
overflowing a bucket (e.g. long bona fide audiobook speech) is randomly cropped
down into a lower bucket instead of being dropped.
"""

from __future__ import annotations

import bisect
import random
from collections import deque
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import torch

Sample = Dict[str, Any]


def crop_to_max(wav: torch.Tensor, max_len: int, random_start: bool) -> torch.Tensor:
    """Crop a 1-D waveform to at most ``max_len`` samples; shorter audio is untouched."""
    n = wav.shape[-1]
    if n <= max_len:
        return wav
    start = random.randint(0, n - max_len) if random_start else 0
    return wav[start : start + max_len]


def bucket_index(n_samples: int, boundaries: Sequence[int]) -> int:
    """Index of the smallest bucket ceiling that fits ``n_samples``."""
    idx = bisect.bisect_left(boundaries, n_samples)
    if idx >= len(boundaries):
        raise ValueError(f"{n_samples} samples exceed the largest bucket ({boundaries[-1]}); crop first")
    return idx


class _Batch(list):
    """A batch (list of samples) carrying the emitting bucketer's cumulative counters."""

    stats: Optional[Dict[str, int]] = None


class LabelBalancedBucketer:
    """WebDataset ``compose`` stage: iterator of samples -> iterator of batches (lists).

    Balanced batches carry ``.stats`` (worker id and cumulative seen / cropped / dropped
    counts of this worker's bucketer) so training telemetry can report drop and crop rates.
    """

    def __init__(
        self,
        boundaries: Sequence[int],
        max_batch_samples: int,
        balance_labels: bool = True,
        queue_cap: int = 256,
        seed: Optional[int] = None,
    ) -> None:
        self.boundaries = sorted(int(b) for b in boundaries)
        self.balance_labels = balance_labels
        self.queue_cap = queue_cap
        self.rng = random.Random(seed)
        min_needed = (2 if balance_labels else 1) * self.boundaries[-1]
        if max_batch_samples < min_needed:
            raise ValueError(f"max_batch_samples={max_batch_samples} cannot hold one batch of the largest bucket")
        sizes = [max_batch_samples // b for b in self.boundaries]
        self.batch_sizes = [s // 2 * 2 for s in sizes] if balance_labels else sizes
        self.n_cropped = 0
        self.n_dropped = 0
        self.n_seen = 0

    def bucket_of(self, n_samples: int) -> int:
        return bucket_index(n_samples, self.boundaries)

    def __call__(self, samples: Iterable[Sample]) -> Iterator[List[Sample]]:
        if self.balance_labels:
            info = torch.utils.data.get_worker_info()
            worker = info.id if info is not None else 0
            queues = [(deque(), deque()) for _ in self.boundaries]
            for sample in samples:
                self.n_seen += 1
                for batch in self._push_balanced(sample, queues):
                    batch = _Batch(batch)
                    batch.stats = {"worker": worker, "seen": self.n_seen, "cropped": self.n_cropped,
                                   "dropped": self.n_dropped}
                    yield batch
            return

        queues = [[] for _ in self.boundaries]
        for sample in samples:
            b = self.bucket_of(sample["wav"].shape[-1])
            queues[b].append(sample)
            if len(queues[b]) == self.batch_sizes[b]:
                yield queues[b]
                queues[b] = []
        for q in queues:  # finite stream (val/test): emit the remainder
            if q:
                yield q

    def _push_balanced(self, sample: Sample, queues) -> Iterator[List[Sample]]:
        b = self.bucket_of(sample["wav"].shape[-1])
        q = queues[b][int(sample["label"])]
        q.append(sample)
        half = self.batch_sizes[b] // 2
        spoof_q, bona_q = queues[b]
        if len(spoof_q) >= half and len(bona_q) >= half:
            batch = [spoof_q.popleft() for _ in range(half)] + [bona_q.popleft() for _ in range(half)]
            self.rng.shuffle(batch)
            yield batch
        elif len(q) > self.queue_cap:
            oldest = q.popleft()
            if b == 0:
                self.n_dropped += 1
                return
            yield from self._push_balanced(self._crop_into_lower_bucket(oldest, b), queues)

    def _crop_into_lower_bucket(self, sample: Sample, b: int) -> Sample:
        j = self.rng.randrange(b)
        lo = self.boundaries[j - 1] + 1 if j > 0 else 1
        new_len = self.rng.randint(lo, self.boundaries[j])
        wav = sample["wav"]
        start = self.rng.randint(0, wav.shape[-1] - new_len)
        self.n_cropped += 1
        return {**sample, "wav": wav[start : start + new_len], "cropped": True}


def collate_padded(
    batch: List[Sample], boundaries: Sequence[int]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str], Dict[str, List[Any]]]:
    """Zero-pad a batch to its bucket ceiling -> (wav [B, T], lengths [B], labels [B], keys, meta).

    ``meta`` holds per-sample telemetry/metric fields as lists: ``corpus``, ``aug`` (augmentation
    method, ``None`` when none ran) and ``cropped`` (moved into a lower bucket by the bucketer).
    """
    lengths = torch.tensor([s["wav"].shape[-1] for s in batch], dtype=torch.long)
    ceiling = sorted(boundaries)[bucket_index(int(lengths.max()), sorted(boundaries))]
    wav = torch.zeros(len(batch), ceiling, dtype=batch[0]["wav"].dtype)
    for i, s in enumerate(batch):
        wav[i, : lengths[i]] = s["wav"]
    labels = torch.tensor([int(s["label"]) for s in batch], dtype=torch.long)
    keys = [s.get("__key__", "") for s in batch]
    meta = {
        "corpus": [s.get("corpus", "unknown") for s in batch],
        "aug": [s.get("aug") for s in batch],
        "cropped": [bool(s.get("cropped", False)) for s in batch],
        "bucketer": getattr(batch, "stats", None),
    }
    if "pilot_pool" in batch[0]:
        for key in ("pilot_pool", "pilot_lang", "pilot_bandwidth", "pilot_source"):
            meta[key] = [sample.get(key, "") for sample in batch]
        meta["pilot_duration"] = [
            next((name for limit, name in ((16000, "le1s"), (24000, "1-1.5s"), (32000, "1.5-2s"))
                  if len(sample["wav"]) <= limit), "gt2s")
            for sample in batch
        ]
        meta["pilot_label"] = [sample["label"] for sample in batch]
    return wav, lengths, labels, keys, meta
