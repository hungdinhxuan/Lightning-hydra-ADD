"""Full-length WebDataset datamodule with duration bucketing (Dec 2026 large-scale stack).

Reads registry shards (``<utt_id>.flac`` 16 kHz mono + ``<utt_id>.json`` with
``label`` = ``bona``/``spoof``), see dsd-corpus-data-registry ``USAGE.md``.

* train: resampled (infinite) shard stream -> crop to the largest bucket ->
  label-balanced duration buckets -> padded batches. ``train_epoch_batches``
  only defines a virtual epoch for logging; training length is
  ``trainer.max_steps``. Every rank draws from its own infinite stream, so
  ranks can never run out of data at different times (no DDP hang).
* train shards are interleaved ``shard_interleave`` at a time per worker: registry
  shards are built per storage host, so one shard can hold a single corpus (v6:
  aisrc6 shards are 100% MLS bona fide). Reading one shard at a time starves the
  label-balanced bucketer and makes each step's batch come from one corpus pair.
* val: each shard read once, split across ranks/workers, unbalanced buckets, head
  crop (deterministic). ``val_mode`` picks ``fast_val_shards`` (fixed stratified
  dev subset, monitoring) or ``val_shards`` (full dev, model selection); the
  ``ValidationSchedule`` callback flips it before each validation run.
* test: batch size 1, no crop/pad -> ``(wav [1, T], [utt_id])`` for score export.
"""

from __future__ import annotations

import io
import json
import os
from functools import partial
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Union

import soundfile as sf
import torch
import webdataset as wds
from lightning import LightningDataModule
from webdataset.compat import FluidInterface

from src.data.bucketing import LabelBalancedBucketer, collate_padded, crop_to_max

def _init_worker(_worker_id: int, rank: int = 0) -> None:
    """One BLAS/OpenMP thread per DataLoader worker.

    Each worker otherwise keeps a full-size OpenBLAS pool (32 threads on aisrc7); with
    2 ranks x 12 workers running augmentation the CPU was oversubscribed (load ~120) and
    training ran at 478 instead of ~1600 audio-s/s. torch itself is already limited to one
    thread per worker by the DataLoader.
    """
    from lightning.fabric.utilities.seed import pl_worker_init_function
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)
    # Passing a worker_init_fn stops Lightning adding its own, and torch alone seeds every
    # worker from a base seed that is the same on every rank (seed_everything). Worker k of
    # rank 0 and of rank 1 then drew identical python/numpy/torch random streams: the same
    # augmentation method, RawBoost noise, SNR, noise file, RIR and crop offset for the n-th
    # sample on each GPU. Lightning's init folds the global rank into the seed; the rank is bound
    # at loader creation because a spawned worker would not inherit it.
    pl_worker_init_function(_worker_id, rank)


LABEL_TO_INT = {"bona": 1, "bonafide": 1, "bona-fide": 1, "spoof": 0}


def corpus_of(meta: Dict[str, Any]) -> str:
    """Corpus name used for sampling telemetry and per-corpus EER.

    Registry v6 sidecars carry the quota ``group``; older sidecars fall back to the same
    naming: ``dec2026_<corpus>`` source datasets, and ``core:<top dir>`` for pool rows.
    """
    if meta.get("group"):
        return str(meta["group"])
    source_dataset = str(meta.get("source_dataset") or "")
    if source_dataset.startswith("dec2026_"):
        return source_dataset[len("dec2026_"):]
    parts = str(meta.get("raw_path") or "").split("/")
    if len(parts) > 3 and parts[0] == "raw_data":
        return f"core:{parts[2]}"
    return source_dataset or "unknown"


def resolve_shards(spec: Union[str, Sequence[str]], root: str = "") -> Union[str, List[str]]:
    """A ``.txt`` shard list (one path per line, relative to ``root``), a list, or a brace pattern."""
    if isinstance(spec, str) and spec.endswith(".txt"):
        with open(spec, "r", encoding="utf-8") as f:
            spec = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    if isinstance(spec, str):
        return spec if os.path.isabs(spec) or not root else os.path.join(root, spec)
    return [p if os.path.isabs(p) or not root else os.path.join(root, p) for p in spec]


def tile_to_min(wav: torch.Tensor, min_len: int) -> torch.Tensor:
    """Repeat audio shorter than ``min_len`` (XLS-R needs >= 400 samples for one frame)."""
    n = wav.shape[-1]
    if n >= min_len:
        return wav
    return wav.repeat(-(-min_len // n))[:min_len]


def decode_sample(sample: Dict[str, Any], sample_rate: int, min_len: int) -> Dict[str, Any]:
    audio_key = "flac" if "flac" in sample else "wav"
    data, sr = sf.read(io.BytesIO(sample[audio_key]), dtype="float32", always_2d=True)
    if sr != sample_rate:
        raise ValueError(f"{sample['__key__']}: expected {sample_rate} Hz audio, got {sr} Hz")
    meta = json.loads(sample["json"]) if "json" in sample else {}
    label = meta["label"] if "label" in meta else sample["label"]
    if isinstance(label, bytes):
        label = label.decode("utf-8")
    return {
        "wav": tile_to_min(torch.from_numpy(data[:, 0].copy()), min_len),
        "label": LABEL_TO_INT[label.strip().lower()],
        "__key__": meta.get("utt_id", sample["__key__"]),
        "corpus": corpus_of(meta),
    }


def _crop(sample: Dict[str, Any], max_len: int, random_start: bool = True) -> Dict[str, Any]:
    sample["wav"] = crop_to_max(sample["wav"], max_len, random_start=random_start)
    return sample


class _FluidPipeline(wds.DataPipeline, FluidInterface):
    """DataPipeline with the ``.map/.shuffle/.compose`` chaining that ``wds.WebDataset`` has."""


class _ValLoaders:
    """Iterable that serves the fast or full validation loader, chosen at ``iter()`` time.

    Lightning builds the val dataloader once and re-iterates it for every validation run;
    the evaluation loop calls ``iter()`` after ``on_train_batch_end``, where
    ``ValidationSchedule`` sets ``datamodule.val_mode``.
    """

    def __init__(self, datamodule: "BucketDataModule", loaders: Dict[str, Any]) -> None:
        self.datamodule, self.loaders = datamodule, loaders

    def __iter__(self):
        return iter(self.loaders[self.datamodule.val_mode])


def _to_test_tuple(sample: Dict[str, Any]):
    return sample["wav"].unsqueeze(0), [sample["__key__"]]


class BucketDataModule(LightningDataModule):
    def __init__(
        self,
        train_shards: Union[str, List[str]],
        val_shards: Union[str, List[str]],
        test_shards: Union[str, List[str], None] = None,
        shard_root: str = "",
        sample_rate: int = 16000,
        bucket_boundaries_sec: Sequence[float] = (2.0, 4.0, 6.0, 8.0, 12.0, 16.0),
        max_batch_seconds: float = 480.0,
        queue_cap: int = 256,
        sample_shuffle: int = 2000,
        train_epoch_batches: int = 1000,
        min_duration_sec: float = 0.1,
        num_workers: int = 8,
        pin_memory: bool = True,
        prefetch_factor: Optional[int] = None,
        augmentation_methods: Optional[List[str]] = None,
        augmentation_args: Optional[Dict[str, Any]] = None,
        shard_interleave: int = 1,
        fast_val_shards: Union[str, List[str], None] = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.boundaries = [int(round(s * sample_rate)) for s in sorted(bucket_boundaries_sec)]
        self.max_batch_samples = int(round(max_batch_seconds * sample_rate))
        self.min_len = max(400, int(round(min_duration_sec * sample_rate)))
        self.val_mode = "full"  # "fast" | "full"; set by callbacks.validation_schedule.ValidationSchedule

    def _decoded(self, shards, **wds_kwargs) -> wds.WebDataset:
        urls = resolve_shards(shards, self.hparams.shard_root)
        ds = wds.WebDataset(urls, handler=wds.warn_and_continue, empty_check=False, **wds_kwargs)
        return ds.map(partial(decode_sample, sample_rate=self.hparams.sample_rate, min_len=self.min_len))

    def _train_source(self) -> wds.DataPipeline:
        # Resampled shards are drawn independently per rank and worker (webdataset seeds them
        # from rank/worker id, pid, time and urandom), so no node/worker splitting:
        # webdataset 0.2.100 would otherwise insert `single_node_only`, which raises under DDP.
        urls = resolve_shards(self.hparams.train_shards, self.hparams.shard_root)
        streams = [
            wds.WebDataset(urls, handler=wds.warn_and_continue, empty_check=False, resampled=True,
                           shardshuffle=True, nodesplitter=None, workersplitter=None)
            for _ in range(max(1, int(self.hparams.shard_interleave)))
        ]
        source = streams[0] if len(streams) == 1 else wds.RandomMix(streams)
        # zero-arg callable source: DataPipeline calls `.run()` on a WebDataset given as a stage
        return _FluidPipeline(
            partial(iter, source), wds.map(partial(decode_sample, sample_rate=self.hparams.sample_rate, min_len=self.min_len))
        )

    def _check_val_shards(self, shards) -> None:
        """Every rank must get at least one shard: a rank with no validation batch deadlocks DDP
        (it skips the forward pass that the other ranks' collectives wait on)."""
        world = self.trainer.world_size if self.trainer is not None else 1
        urls = resolve_shards(shards, self.hparams.shard_root)
        n = 1 if isinstance(urls, str) else len(urls)
        if isinstance(urls, list) and n < world:
            raise ValueError(f"{n} validation shards for {world} ranks: every rank needs at least one shard")

    def _loader(self, dataset, **kwargs) -> wds.WebLoader:
        workers = int(self.hparams.num_workers)
        extra = {}
        if workers > 0:
            extra["persistent_workers"] = True
            rank = self.trainer.global_rank if self.trainer is not None else 0
            extra["worker_init_fn"] = partial(_init_worker, rank=rank)
            if self.hparams.prefetch_factor is not None:
                extra["prefetch_factor"] = int(self.hparams.prefetch_factor)
        return wds.WebLoader(
            dataset, batch_size=None, num_workers=workers, pin_memory=self.hparams.pin_memory, **extra, **kwargs
        )

    def train_dataloader(self) -> wds.WebLoader:
        ds = self._train_source()
        ds = ds.map(partial(_crop, max_len=self.boundaries[-1]))
        if self.hparams.augmentation_methods:
            from src.data.dataset_optimized import _make_augment_map

            # augwrapper reads args as attributes and also sets new ones (args.input_path), which a
            # struct-mode DictConfig rejects, so hand it a plain namespace.
            aug_args = SimpleNamespace(**dict(self.hparams.augmentation_args or {}))
            ds = ds.map(
                _make_augment_map(list(self.hparams.augmentation_methods), aug_args, self.hparams.sample_rate)
            )
        if self.hparams.sample_shuffle > 0:
            ds = ds.shuffle(self.hparams.sample_shuffle)
        bucketer = LabelBalancedBucketer(self.boundaries, self.max_batch_samples, queue_cap=self.hparams.queue_cap)
        ds = ds.compose(bucketer).map(partial(collate_padded, boundaries=self.boundaries))
        return self._loader(ds).with_epoch(int(self.hparams.train_epoch_batches))

    def _val_loader(self, shards) -> wds.WebLoader:
        self._check_val_shards(shards)
        ds = self._decoded(shards, shardshuffle=False, nodesplitter=wds.split_by_node)
        ds = ds.map(partial(_crop, max_len=self.boundaries[-1], random_start=False))
        bucketer = LabelBalancedBucketer(self.boundaries, self.max_batch_samples, balance_labels=False)
        ds = ds.compose(bucketer).map(partial(collate_padded, boundaries=self.boundaries))
        return self._loader(ds)

    def val_dataloader(self):
        full = self._val_loader(self.hparams.val_shards)
        if self.hparams.fast_val_shards is None:
            return full
        return _ValLoaders(self, {"full": full, "fast": self._val_loader(self.hparams.fast_val_shards)})

    def test_dataloader(self) -> wds.WebLoader:
        if self.hparams.test_shards is None:
            raise ValueError("test_shards is not set")
        ds = self._decoded(self.hparams.test_shards, shardshuffle=False, nodesplitter=wds.split_by_node)
        return self._loader(ds.map(_to_test_tuple))
