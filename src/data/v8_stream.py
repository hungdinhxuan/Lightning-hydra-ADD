"""v8 training / validation streams read straight from the v8 index (no re-sharding).

Index TSV columns: utt_id, label (bona|spoof), corpus, unit, model, lang, duration, path, offset, size.
``offset >= 0``: the clip is a member of a registry tar (``path``) at that byte range; ``offset < 0``: ``path``
is a 16 kHz FLAC file.

Training draws (user decisions 2026-12-07/08):
  * labels alternate, the duration bucketer then builds label-balanced batches per duration bucket;
  * two-level balancing: spoof -> model family -> unit (generator) -> language -> clip,
    bona -> corpus -> language -> clip; a family / corpus with n clips gets weight n / max(n, floor)
    (equal share above ``floor``, tiny ones are not replayed hundreds of times);
  * ``p_codec``: the draw is replaced by a neural-codec resynthesis of a train clip of the same label
    (precomputed pool, codec_pool/index.tsv), so codec artefacts appear on both labels;
  * anti-shortcut preprocessing on every clip, both labels (v8 shortcut audit: 21 acoustic features gave AUC
    0.968): DC removal, digital-zero and silence trimming with low-level noise padding, random speech level
    with occasional clipping, random band limiting;
  * ``p_short``: speech-dense crop of 0.5-2 s (ultrashort robustness), both labels;
  * ``augment``: a ``V8Augment`` (src/data/v8_augment.py, Teffic / VeriSpoof-Plus coverage, called on the
    cropped numpy clip with the stream rng) or the older per-sample menu map from dataset_optimized.
Arrays are numpy buffers built once in the main process: forked DataLoader workers share them copy-on-write.
"""

from __future__ import annotations

import io
import os
import random
from functools import partial
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import soundfile as sf
import soxr
import torch

from src.data.bucket_datamodule import BucketDataModule, _FluidPipeline, _ValLoaders, tile_to_min
from src.data.bucketing import LabelBalancedBucketer, collate_padded, crop_to_max
from src.data.replay_pilot import speech_crop

SR = 16000
COLS = ["utt_id", "label", "corpus", "unit", "model", "lang", "duration", "path", "offset", "size"]


def _bytes(values) -> np.ndarray:
    """utf-8 fixed-width byte array (paths / keys can be non-ASCII)."""
    return np.array([v.encode("utf-8") for v in values])


def load_index(path: str, extra_cols: Sequence[str] = ()) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype=str, quoting=3, keep_default_na=False, usecols=COLS + list(extra_cols))
    df["offset"] = pd.to_numeric(df.offset).astype(np.int64)
    df["size"] = pd.to_numeric(df["size"]).astype(np.int64)
    df["duration"] = pd.to_numeric(df.duration, errors="coerce").astype(np.float32)
    return df


class ClipReader:
    """Shared clip storage (numpy) + per-worker reader with a small LRU of open tar handles."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.path = _bytes(df.path)  # fixed-width bytes: no per-element refcounts
        self.offset = df.offset.to_numpy()
        self.size = df["size"].to_numpy()
        self.key = _bytes(df.utt_id)
        self._open: Dict[bytes, object] = {}

    def __call__(self, i: int) -> np.ndarray:
        path, off = self.path[i], int(self.offset[i])
        if off >= 0:
            h = self._open.pop(path, None)
            if h is None:
                if len(self._open) >= 48:
                    self._open.pop(next(iter(self._open))).close()
                h = open(path, "rb")
            self._open[path] = h
            raw = os.pread(h.fileno(), int(self.size[i]), off)
            x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        else:
            x, sr = sf.read(path.decode(), dtype="float32", always_2d=True)
        x = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
        if sr != SR:
            x = soxr.resample(x, sr, SR).astype(np.float32)
        return x


def deshortcut(x: np.ndarray, rng: random.Random, p_band: float = 0.15, p_clip: float = 0.03) -> np.ndarray:
    """Remove label-correlated recording artefacts found by the v8 shortcut audit (both labels)."""
    x = x.astype(np.float32, copy=True)
    x -= x.mean()  # DC offset: spoofceleb a07/a10, asvspoof2015 S3/S4, for_norm
    # exact digital-zero runs at the ends (edge-tts / mailabs / aihub / K-SASV padding)
    nz = np.flatnonzero(np.abs(x) > 1e-5)
    if len(nz) == 0:
        return x
    x = x[nz[0] : nz[-1] + 1]
    # leading / trailing silence (frames 40 dB under the loudest) cut to a random 0-0.2 s
    f = SR // 50
    n = len(x) // f
    e = 10 * np.log10((x[: n * f].reshape(n, f) ** 2).mean(axis=1) + 1e-12) if n >= 3 else np.zeros(0)
    act = np.flatnonzero(e > max(e.max() - 40.0, -70.0)) if len(e) else e
    if len(act):
        lead = max(0, act[0] * f - int(rng.uniform(0, 0.2) * SR))
        tail = min(len(x), (act[-1] + 1) * f + int(rng.uniform(0, 0.2) * SR))
        x = x[lead:tail]
        e_act = e[act]
        speech_db = float(10 * np.log10(np.mean(10 ** (e_act / 10)) + 1e-12))
    else:
        speech_db = float(10 * np.log10(np.mean(x ** 2) + 1e-12))
    # random speech level (-32..-16 dBFS) instead of corpus-specific loudness / peak normalisation
    x *= 10 ** ((rng.uniform(-32.0, -16.0) - speech_db) / 20)
    # noise-filled padding (TTS silence is digitally clean, recorded silence is not)
    if rng.random() < 0.5:
        a, b = (int(rng.uniform(0, 0.5) * SR) for _ in range(2))
        level = 10 ** (rng.uniform(-70.0, -50.0) / 20)
        x = np.concatenate([np.zeros(a, np.float32), x, np.zeros(b, np.float32)])
        x += np.random.default_rng(rng.getrandbits(32)).standard_normal(len(x)).astype(np.float32) * level
    if rng.random() < p_band:  # band limiting (telephone / low-rate channels; narrowband TTS units)
        mid = rng.choice((8000, 11025, 12000))
        x = soxr.resample(soxr.resample(x, SR, mid), mid, SR).astype(np.float32)
    peak = float(np.abs(x).max()) + 1e-9
    if rng.random() < p_clip:  # occasional hard clipping on both labels (replaydf / had are clipped)
        x = np.clip(x * rng.uniform(1.2, 2.5) / peak, -1.0, 1.0)
    elif peak > 0.99:
        x *= 0.99 / peak
    return x


class _Tree:
    """label -> weighted keys (family / corpus) -> units -> languages -> clip index arrays."""

    def __init__(self, df: pd.DataFrame, floor: int) -> None:
        self.keys, self.weights, self.units = {}, {}, {}
        for label in (0, 1):
            d = df[df.label_i == label]
            key = d.model if label == 0 else d.corpus
            groups = d.groupby([key.values, d.unit.values, d.lang.values]).indices  # values: row positions in d
            pos = d.index.to_numpy()
            tree: Dict[str, Dict[str, List[np.ndarray]]] = {}
            for (k, u, _), ix in groups.items():
                tree.setdefault(k, {}).setdefault(u, []).append(pos[ix].astype(np.int64))
            ks = sorted(tree)
            n = np.array([sum(len(a) for langs in tree[k].values() for a in langs) for k in ks], dtype=np.float64)
            self.keys[label] = ks
            self.weights[label] = list(np.cumsum(n / np.maximum(n, floor)))
            self.units[label] = [list(tree[k].values()) for k in ks]

    def draw(self, label: int, rng: random.Random) -> int:
        k = rng.choices(range(len(self.keys[label])), cum_weights=self.weights[label], k=1)[0]
        langs = rng.choice(self.units[label][k])
        arr = rng.choice(langs)
        return int(arr[rng.randrange(len(arr))])


class V8TrainStream:
    def __init__(self, index: str, floor: int = 2000, codec_index: Optional[str] = None, p_codec: float = 0.0,
                 p_short: float = 0.1, p_band: float = 0.15, p_clip: float = 0.03, min_len: int = 400,
                 max_len: int = 16 * SR, augment=None, deshortcut_on: bool = True,
                 no_short_corpora: Sequence[str] = (), extra_pools: Sequence[dict] = ()) -> None:
        df = load_index(index)
        df["label_i"] = (df.label == "bona").astype(np.int8)
        self.reader = ClipReader(df)
        self.label = df.label_i.to_numpy()
        self.corpus = _bytes(df.corpus)
        self.tree = _Tree(df, floor)
        # extra pools (v8tw-r rehearsal fine-tune): per label, a draw comes from pool k with probability p_<label>,
        # otherwise from the main index. Each pool keeps its own balancing tree; augment=false for pre-rendered pools.
        self.pools = []
        p_sum = {0: 0.0, 1: 0.0}
        for spec in extra_pools:
            pdf = load_index(spec["index"])
            pdf["label_i"] = (pdf.label == "bona").astype(np.int8)
            p = {0: float(spec.get("p_spoof", 0.0)), 1: float(spec.get("p_bona", 0.0))}
            for lab in (0, 1):
                if p[lab] > 0 and not (pdf.label_i == lab).any():
                    raise ValueError(f"extra pool {spec['index']}: p>0 for a label it has no clips of")
                p_sum[lab] += p[lab]
            self.pools.append((p, ClipReader(pdf), _bytes(pdf.corpus), _Tree(pdf, floor), bool(spec.get("augment", True))))
        if max(p_sum.values()) > 1.0:
            raise ValueError(f"extra pool probabilities sum above 1: {p_sum}")
        self.codec = {0: None, 1: None}
        if codec_index and p_codec > 0:
            c = pd.read_csv(codec_index, sep="\t", dtype=str, quoting=3, keep_default_na=False)
            c = c[c.cid.isin(set(df.utt_id))]
            for lab in (0, 1):
                s = c[c.label.eq("bona" if lab else "spoof")]
                self.codec[lab] = (_bytes(s.out_path), _bytes(s.corpus), _bytes(s.cid), _bytes(s.codec + "_" + s.setting))
        self.p_codec, self.p_short, self.p_band, self.p_clip = p_codec, p_short, p_band, p_clip
        self.min_len, self.max_len, self.augment, self.deshortcut_on = min_len, max_len, augment, deshortcut_on
        # partial-spoof corpora: a 0.5-2 s crop can miss the fake span and leave a bona-only clip labelled spoof
        self.no_short = frozenset(no_short_corpora)

    def _one(self, label: int, rng: random.Random) -> Optional[dict]:
        codec, aug_on = None, True
        pool = self.codec[label]
        if pool is not None and rng.random() < self.p_codec:
            j = rng.randrange(len(pool[0]))
            x, sr = sf.read(pool[0][j].decode(), dtype="float32")
            key, corpus, codec = pool[2][j].decode(), pool[1][j].decode(), pool[3][j].decode()
        else:
            reader, corpora, tree = self.reader, self.corpus, self.tree
            u = rng.random() if self.pools else 1.0
            for p, p_reader, p_corpus, p_tree, p_aug in self.pools:
                if u < p[label]:
                    reader, corpora, tree, aug_on = p_reader, p_corpus, p_tree, p_aug
                    break
                u -= p[label]
            i = tree.draw(label, rng)
            x = reader(i)
            key, corpus = reader.key[i].decode("utf-8"), corpora[i].decode("utf-8")
        if self.deshortcut_on:
            x = deshortcut(x, rng, self.p_band, self.p_clip)
        if rng.random() < self.p_short and corpus not in self.no_short:
            x = speech_crop(x, int(rng.uniform(0.5, 2.0) * SR), SR)
        w = crop_to_max(tile_to_min(torch.from_numpy(np.ascontiguousarray(x)), self.min_len), self.max_len, True)
        s = {"wav": w, "label": label, "__key__": key, "corpus": corpus}
        if self.augment is not None and codec is None and aug_on:
            if hasattr(self.augment, "ops"):  # V8Augment
                y, s["aug"] = self.augment(w.numpy(), rng)
                s["wav"] = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
            else:
                s = self.augment(s)
        elif codec is not None:
            s["aug"] = f"codec_pool:{codec}"
        return s

    def __iter__(self):
        rng = random.Random(random.getrandbits(64))  # per-worker stream, seeded by _init_worker
        label = rng.randrange(2)
        while True:
            try:
                s = self._one(label, rng)
            except Exception as e:  # unreadable clip: skip it, never stall the stream
                print(f"[v8 stream] skip: {type(e).__name__}: {str(e)[:120]}", flush=True)
                continue
            label ^= 1
            yield s


class V8EvalStream:
    """Finite, deterministic pass over a dev index split across ranks and workers; head crop, no aug.
    ``corpus`` in the batch meta is the dev ``group`` (spoof:<family> / bona:<corpus>) -> per-group EER."""

    def __init__(self, index: str, rank: int, world: int, max_len: int, min_len: int = 400) -> None:
        df = load_index(index, extra_cols=["group"])
        df = df.iloc[rank::world].reset_index(drop=True)
        self.reader = ClipReader(df)
        self.label = (df.label == "bona").to_numpy().astype(np.int64)
        self.group = _bytes(df.group)
        self.max_len, self.min_len = max_len, min_len

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info is not None else (0, 1)
        for i in range(wid, len(self.label), nw):
            try:
                x = self.reader(i)
            except Exception as e:
                print(f"[v8 eval] skip {self.reader.key[i].decode()}: {type(e).__name__}", flush=True)
                continue
            w = crop_to_max(tile_to_min(torch.from_numpy(np.ascontiguousarray(x)), self.min_len), self.max_len, False)
            yield {"wav": w, "label": int(self.label[i]), "__key__": self.reader.key[i].decode(),
                   "corpus": self.group[i].decode()}


class V8DataModule(BucketDataModule):
    def __init__(self, train_index: str, val_index: str, fast_val_index: Optional[str] = None,
                 codec_index: Optional[str] = None, p_codec: float = 0.1, p_short: float = 0.1,
                 p_band: float = 0.15, p_clip: float = 0.03, balance_floor: int = 2000,
                 deshortcut: bool = True, aug_policy: str = "v8", p_aug: float = 0.5, aug_max_ops: int = 2,
                 aug_weights: Optional[dict] = None, no_short_corpora: Optional[Sequence[str]] = None,
                 extra_pools: Optional[Sequence[dict]] = None, **kwargs) -> None:
        # the shard fields are unused here; ValidationSchedule checks hparams.fast_val_shards for a fast subset
        kwargs["train_shards"], kwargs["val_shards"], kwargs["fast_val_shards"] = train_index, val_index, fast_val_index
        super().__init__(**kwargs)
        self.v8 = dict(train_index=train_index, val_index=val_index, fast_val_index=fast_val_index,
                       codec_index=codec_index, p_codec=p_codec, p_short=p_short, p_band=p_band, p_clip=p_clip,
                       floor=balance_floor, deshortcut=deshortcut, aug_policy=aug_policy, p_aug=p_aug,
                       aug_max_ops=aug_max_ops, aug_weights=dict(aug_weights or {}),
                       no_short_corpora=list(no_short_corpora or []),
                       extra_pools=[dict(e) for e in (extra_pools or [])])

    def train_dataloader(self):
        augment, v = None, self.v8
        args = SimpleNamespace(**dict(self.hparams.augmentation_args or {}))
        if v["aug_policy"] == "v8":
            from src.data.v8_augment import V8Augment

            augment = V8Augment(args, v["p_aug"], v["aug_max_ops"], v["aug_weights"])
        elif v["aug_policy"] == "menu" and self.hparams.augmentation_methods:
            from src.data.dataset_optimized import _make_augment_map

            augment = _make_augment_map(list(self.hparams.augmentation_methods), args, self.hparams.sample_rate)
        elif v["aug_policy"] != "none":
            raise ValueError(f"aug_policy {v['aug_policy']!r}: v8 | menu | none")
        stream = V8TrainStream(v["train_index"], v["floor"], v["codec_index"], v["p_codec"], v["p_short"],
                               v["p_band"], v["p_clip"], self.min_len, self.boundaries[-1], augment, v["deshortcut"],
                               v["no_short_corpora"], v["extra_pools"])
        ds = _FluidPipeline(partial(iter, stream))
        if self.hparams.sample_shuffle > 0:
            ds = ds.shuffle(self.hparams.sample_shuffle)
        bucketer = LabelBalancedBucketer(self.boundaries, self.max_batch_samples, queue_cap=self.hparams.queue_cap)
        ds = ds.compose(bucketer).map(partial(collate_padded, boundaries=self.boundaries))
        return self._loader(ds).with_epoch(int(self.hparams.train_epoch_batches))

    def _eval_loader(self, index: str):
        rank = self.trainer.global_rank if self.trainer is not None else 0
        world = self.trainer.world_size if self.trainer is not None else 1
        ds = _FluidPipeline(partial(iter, V8EvalStream(index, rank, world, self.boundaries[-1], self.min_len)))
        bucketer = LabelBalancedBucketer(self.boundaries, self.max_batch_samples, balance_labels=False)
        ds = ds.compose(bucketer).map(partial(collate_padded, boundaries=self.boundaries))
        return self._loader(ds)

    def val_dataloader(self):
        full = self._eval_loader(self.v8["val_index"])
        if not self.v8["fast_val_index"]:
            return full
        return _ValLoaders(self, {"full": full, "fast": self._eval_loader(self.v8["fast_val_index"])})
