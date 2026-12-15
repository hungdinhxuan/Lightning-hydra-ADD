#!/usr/bin/env python3
"""Build the fixed, stratified fast-validation subset of a dev shard set.

Selection is per (corpus, label) cell -- corpus as ``src.data.bucket_datamodule.corpus_of``
names it -- keeping the ``--per-cell`` utterances with the smallest sha256(seed + utt_id), so
the subset is fixed for a given dev set and seed, and every cell is represented whatever its
size. Pass 1 reads only the JSON sidecars (tar headers + tiny members, audio is skipped by
seeking); pass 2 copies the chosen members byte-for-byte into ``--n-shards`` new tars (no
re-encoding), round-robin so each output shard holds a mix of cells.

  .venv-dec2026/bin/python scripts/dec2026/make_val_subset.py \\
      --shards $R/data/development/releases/v6.0.0/dev_shards.txt --shard-root $R \\
      --out-dir $R/data/development/releases/v6.0.0/dev_fast --per-cell 400 --n-shards 8

Writes ``dev_fast_shards.txt`` (absolute paths), ``dev_fast-%06d.tar`` and ``summary.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
from collections import defaultdict
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.data.bucket_datamodule import LABEL_TO_INT, corpus_of, resolve_shards  # noqa: E402

Member = Tuple[str, int, List[tarfile.TarInfo]]  # (shard, -, members of one sample)


def read_sidecars(shards: List[str]) -> Dict[str, dict]:
    """utt key -> {shard, members, corpus, label}; reads only the .json members."""
    samples: Dict[str, dict] = {}
    for shard in shards:
        with tarfile.open(shard, "r:") as tar:
            for info in tar:
                if not info.isfile():
                    continue
                key, _, ext = info.name.rpartition("/")[2].partition(".")
                entry = samples.setdefault(key, {"shard": shard, "members": []})
                entry["members"].append(info)
                if ext == "json":
                    meta = json.loads(tar.extractfile(info).read())
                    entry["corpus"] = corpus_of(meta)
                    entry["label"] = LABEL_TO_INT[str(meta["label"]).strip().lower()]
    return samples


def select(samples: Dict[str, dict], per_cell: int, seed: str) -> List[str]:
    cells: Dict[Tuple[str, int], List[Tuple[str, str]]] = defaultdict(list)
    for key, s in samples.items():
        if "label" not in s:
            raise ValueError(f"{key} in {s['shard']} has no JSON sidecar")
        rank = hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()
        cells[(s["corpus"], s["label"])].append((rank, key))
    chosen: List[str] = []
    for cell in sorted(cells):
        chosen += [key for _, key in sorted(cells[cell])[:per_cell]]
    return chosen


def write_shards(samples: Dict[str, dict], chosen: List[str], out_dir: str, n_shards: int) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = [os.path.join(out_dir, f"dev_fast-{i:06d}.tar") for i in range(n_shards)]
    outs = [tarfile.open(p, "w", format=tarfile.USTAR_FORMAT) for p in paths]
    by_shard: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for i, key in enumerate(chosen):
        by_shard[samples[key]["shard"]].append((i % n_shards, key))
    for shard, items in sorted(by_shard.items()):  # one sequential pass per source shard
        with tarfile.open(shard, "r:") as tar:
            for target, key in items:
                for info in samples[key]["members"]:
                    clone = tarfile.TarInfo(info.name)
                    clone.size, clone.mtime, clone.mode = info.size, 0, 0o444
                    outs[target].addfile(clone, tar.extractfile(info))
    for out in outs:
        out.close()
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", required=True, help="dev shard list (.txt) or pattern")
    ap.add_argument("--shard-root", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--per-cell", type=int, default=400)
    ap.add_argument("--n-shards", type=int, default=8, help=">= world size (every rank needs a shard)")
    ap.add_argument("--seed", default="dev_fast_v1")
    args = ap.parse_args()

    shards = resolve_shards(args.shards, args.shard_root)
    shards = [shards] if isinstance(shards, str) else shards
    samples = read_sidecars(shards)
    chosen = select(samples, args.per_cell, args.seed)
    paths = write_shards(samples, chosen, args.out_dir, args.n_shards)
    with open(os.path.join(args.out_dir, "dev_fast_shards.txt"), "w") as f:
        f.write("\n".join(os.path.abspath(p) for p in paths) + "\n")
    cells: Dict[str, int] = defaultdict(int)
    for key in chosen:
        cells[f"{samples[key]['corpus']}/{'bona' if samples[key]['label'] else 'spoof'}"] += 1
    summary = {"source_shards": len(shards), "source_samples": len(samples), "selected": len(chosen),
               "per_cell": args.per_cell, "seed": args.seed, "n_shards": args.n_shards, "cells": dict(cells)}
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
    print(f"{len(chosen):,} of {len(samples):,} dev samples in {len(cells)} cells -> {args.out_dir}")


if __name__ == "__main__":
    main()
