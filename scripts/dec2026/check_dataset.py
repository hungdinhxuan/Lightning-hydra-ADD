#!/usr/bin/env python3
"""Integrity + leakage check of a registry development release before training on it.

Read-only. Metadata checks read manifests, tar headers and the small JSON sidecars
(audio bytes are skipped by seeking); audio checks decode a throttled random sample.

FAIL (exit 1)
  manifest   missing columns, nulls in key columns, bad labels/subsets, duplicate utt_id,
             duplicate raw_sha256 (content duplicates, incl. train<->dev leakage),
             non-positive durations
  eval       raw_sha256 or raw_path shared with any manifest of the evaluation suite
             (pass the active suite, e.g. ``eval_suite.py --version v6.0.0 --link-dir``)
  shards     unreadable tars, sample keys duplicated across shards, keys not in the
             manifest, manifest rows missing from shards (beyond --max-missing-frac),
             sidecar label / subset / raw_sha256 disagreeing with the manifest,
             fast-val subset not inside dev
  audio      undecodable, sample rate != expected, not mono, all-zero, non-finite,
             length off the manifest duration by > --duration-tol-sec
WARN
  train/dev speaker overlap within a corpus, clipping, near-silence, shards dominated by
  one corpus (needs ``data.shard_interleave``), utterances longer than the largest bucket

  .venv-dec2026/bin/python scripts/dec2026/check_dataset.py \\
      --manifest-dir $R/data/development/manifests/v6.0.0 --shard-root $R \\
      --train-shards $R/data/development/releases/v6.0.0/train_shards.txt \\
      --dev-shards $R/data/development/releases/v6.0.0/dev_shards.txt \\
      --fast-val-shards $R/data/development/releases/v6.0.0/dev_fast/dev_fast_shards.txt \\
      --eval-manifest-dir /tmp/eval_v6_links --out-dir logs/dataset_check/v6.0.0
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
import tarfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.data.bucket_datamodule import corpus_of, resolve_shards  # noqa: E402

REQUIRED = ["utt_id", "label", "new_subset", "raw_sha256", "duration", "raw_path"]
BUCKETS = [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 9, 10, 12, 14, 16]


class Report:
    def __init__(self) -> None:
        self.items: List[dict] = []
        self.sections: Dict[str, object] = {}

    def add(self, level: str, check: str, msg: str, **detail) -> None:
        self.items.append({"level": level, "check": check, "message": msg, **detail})
        print(f"[{level}] {check}: {msg}", flush=True)

    @property
    def failed(self) -> bool:
        return any(i["level"] == "FAIL" for i in self.items)


def _corpus_column(df: pd.DataFrame) -> pd.Series:
    if "group" in df and df["group"].notna().all():
        return df["group"].astype(str)
    cols = [c for c in ("group", "source_dataset", "raw_path") if c in df]
    return pd.Series([corpus_of(r) for r in df[cols].to_dict("records")], index=df.index)


def load_manifests(manifest_dir: str, rep: Report) -> pd.DataFrame:
    frames = []
    for split in ("train", "dev"):
        df = pd.read_parquet(os.path.join(manifest_dir, f"{split}.parquet"))
        missing = [c for c in REQUIRED if c not in df]
        if missing:
            rep.add("FAIL", "manifest.columns", f"{split}.parquet lacks {missing}")
            continue
        bad_subset = df["new_subset"].ne(split)
        if bad_subset.any():
            rep.add("FAIL", "manifest.subset", f"{int(bad_subset.sum()):,} rows of {split}.parquet are not '{split}'")
        frames.append(df.assign(split=split))
    df = pd.concat(frames, ignore_index=True)
    df["corpus"] = _corpus_column(df)
    return df


def check_manifest(df: pd.DataFrame, rep: Report, max_sec: float) -> None:
    nulls = {c: int(df[c].isna().sum()) for c in REQUIRED if df[c].isna().any()}
    if nulls:
        rep.add("FAIL", "manifest.nulls", f"null values: {nulls}")
    bad = ~df["label"].isin(["bona", "spoof"])
    if bad.any():
        rep.add("FAIL", "manifest.labels", f"{int(bad.sum()):,} rows with labels {df.loc[bad, 'label'].unique()[:5]}")
    dup = df["utt_id"].duplicated(keep=False)
    if dup.any():
        rep.add("FAIL", "manifest.utt_id_dup", f"{int(dup.sum()):,} rows share an utt_id")
    sha = df.dropna(subset=["raw_sha256"])
    dup = sha["raw_sha256"].duplicated(keep=False)
    if dup.any():
        cross = sha[dup].groupby("raw_sha256")["split"].nunique().gt(1).sum()
        rep.add("FAIL", "manifest.content_dup", f"{int(dup.sum()):,} rows share audio content (raw_sha256); "
                f"{int(cross):,} contents appear in both train and dev",
                by_corpus=sha[dup]["corpus"].value_counts().head(20).to_dict())
    else:
        rep.add("PASS", "manifest.content_dup", "no duplicate raw_sha256 (train/dev disjoint by content)")
    nonpos = df["duration"].le(0)
    if nonpos.any():
        rep.add("FAIL", "manifest.duration", f"{int(nonpos.sum()):,} rows with duration <= 0")
    long = df["duration"].gt(max_sec)
    if long.any():
        rep.add("WARN", "manifest.long", f"{long.mean():.1%} of rows exceed {max_sec:g} s and will be cropped "
                f"(train: random window, val: first {max_sec:g} s)",
                by_corpus=df[long]["corpus"].value_counts().head(10).to_dict())
    if "speaker" in df:
        spk = df.dropna(subset=["speaker"])
        spk = spk[spk["speaker"].astype(str).str.len() > 0]
        both = spk.groupby(["corpus", "speaker"])["split"].nunique()
        overlap = both[both > 1].groupby(level=0).size()
        if len(overlap):
            rep.add("WARN", "manifest.speaker_overlap", "train/dev share speakers in "
                    f"{len(overlap)} corpora (dev EER is optimistic there)", by_corpus=overlap.to_dict())
        else:
            rep.add("PASS", "manifest.speaker_overlap", "no speaker in both train and dev within a corpus")
    if not rep.failed:
        rep.add("PASS", "manifest", f"{len(df):,} rows, labels/subsets/utt_ids valid")


def check_eval_leakage(df: pd.DataFrame, eval_dir: str, rep: Report) -> None:
    shas, rels, names = set(), set(), []
    for name in sorted(os.listdir(eval_dir)):
        if not name.endswith(".parquet"):
            continue
        ev = pd.read_parquet(os.path.join(eval_dir, name), columns=["raw_sha256", "raw_path"])
        shas |= set(ev["raw_sha256"].dropna())
        rels |= set(ev["raw_path"].str.split("/").str[2:].str.join("/"))
        names.append(name)
    hit_sha = df["raw_sha256"].isin(shas)
    hit_rel = df["raw_path"].str.split("/").str[2:].str.join("/").isin(rels)
    if hit_sha.any() or hit_rel.any():
        rep.add("FAIL", "eval.leakage", f"{int(hit_sha.sum()):,} rows share audio and {int(hit_rel.sum()):,} share "
                f"a path with the evaluation suite", by_corpus=df[hit_sha | hit_rel]["corpus"].value_counts().to_dict())
    else:
        rep.add("PASS", "eval.leakage", f"0 rows overlap {len(names)} evaluation manifests "
                f"({len(shas):,} hashes, by raw_sha256 and raw_path)", benchmarks=names)


def scan_shard(path: str) -> dict:
    """Keys, sidecars and member sizes of one tar, reading headers + JSON only."""
    out = {"path": path, "samples": {}, "error": None, "bytes": 0}
    try:
        with tarfile.open(path, "r:") as tar:
            for info in tar:
                if not info.isfile():
                    continue
                key, _, ext = info.name.rpartition("/")[2].partition(".")
                entry = out["samples"].setdefault(key, {"exts": []})
                entry["exts"].append(ext)
                out["bytes"] += info.size
                if ext == "json":
                    entry["meta"] = json.loads(tar.extractfile(info).read())
                else:
                    entry["audio"] = (info.offset_data, info.size, ext)
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)[:300]
    return out


def check_shards(df: pd.DataFrame, lists: Dict[str, str], root: str, workers: int, max_missing_frac: float,
                 rep: Report) -> Dict[str, dict]:
    all_samples: Dict[str, dict] = {}
    for split, spec in lists.items():
        if spec is None:
            continue
        paths = resolve_shards(spec, root)
        paths = [paths] if isinstance(paths, str) else paths
        missing_files = [p for p in paths if not os.path.exists(p)]
        if missing_files:
            rep.add("FAIL", f"shards.{split}.files", f"{len(missing_files)} shard files missing", examples=missing_files[:5])
            paths = [p for p in paths if p not in missing_files]
        with ProcessPoolExecutor(workers) as pool:
            scans = list(pool.map(scan_shard, paths, chunksize=1))
        seen: Dict[str, str] = {}
        dup, purity, errors, side = [], [], [], []
        mismatch = Counter()
        for scan in scans:
            if scan["error"]:
                errors.append((scan["path"], scan["error"]))
                continue
            corpora = Counter()
            for key, s in scan["samples"].items():
                if key in seen:
                    dup.append(key)
                seen[key] = scan["path"]
                meta = s.get("meta", {})
                corpora[corpus_of(meta)] += 1
                side.append((key, meta.get("label"), meta.get("new_subset"), meta.get("raw_sha256")))
                if "audio" not in s or "meta" not in s:
                    mismatch["incomplete_sample"] += 1
                all_samples[key] = {"audio": s.get("audio"), "shard": scan["path"], "split": split}
            if corpora:
                top, n = corpora.most_common(1)[0]
                purity.append({"shard": os.path.basename(scan["path"]), "samples": sum(corpora.values()),
                               "gb": scan["bytes"] / 2**30, "top_corpus": top, "top_frac": n / sum(corpora.values()),
                               "n_corpora": len(corpora)})
        cols = ["utt_id", "label", "new_subset", "raw_sha256"]
        joined = pd.DataFrame(side, columns=cols).merge(df[cols], on="utt_id", suffixes=("_shard", ""))
        for field in cols[1:]:
            got = joined[f"{field}_shard"]
            n = int((got.notna() & got.astype(str).ne(joined[field].astype(str))).sum())
            if n:
                mismatch[field] += n
        del side, joined
        expected = set(df.loc[df["split"].eq(split), "utt_id"])
        keys = set(seen)
        extra, missing = keys - expected, expected - keys
        if errors:
            rep.add("FAIL", f"shards.{split}.read", f"{len(errors)} unreadable shards", examples=errors[:5])
        if dup:
            rep.add("FAIL", f"shards.{split}.dup_keys", f"{len(dup):,} keys appear in more than one place", examples=dup[:5])
        if extra:
            rep.add("FAIL", f"shards.{split}.extra", f"{len(extra):,} shard samples not in the {split} manifest",
                    examples=sorted(extra)[:5])
        frac = len(missing) / max(len(expected), 1)
        if missing:
            level = "FAIL" if frac > max_missing_frac else "WARN"
            rep.add(level, f"shards.{split}.missing", f"{len(missing):,} manifest rows ({frac:.2%}) not in shards",
                    by_corpus=df[df["utt_id"].isin(missing)]["corpus"].value_counts().head(10).to_dict())
        if mismatch:
            rep.add("FAIL", f"shards.{split}.sidecar", f"sidecar disagrees with manifest: {dict(mismatch)}")
        pure = [p for p in purity if p["top_frac"] >= 0.9]
        if pure:
            rep.add("WARN", f"shards.{split}.purity", f"{len(pure)}/{len(purity)} shards are >=90% one corpus "
                    "(set data.shard_interleave so each worker mixes several shards)",
                    by_corpus=Counter(p["top_corpus"] for p in pure).most_common(10))
        rep.sections[f"shards_{split}"] = {
            "n_shards": len(paths), "n_samples": len(keys),
            "samples_per_shard": [int(np.min([p["samples"] for p in purity] or [0])),
                                  int(np.median([p["samples"] for p in purity] or [0])),
                                  int(np.max([p["samples"] for p in purity] or [0]))],
            "gb_total": round(sum(p["gb"] for p in purity), 1),
            "pure_shards": len(pure),
        }
        if not (errors or dup or extra or mismatch) and frac <= max_missing_frac:
            rep.add("PASS", f"shards.{split}", f"{len(paths)} shards, {len(keys):,} samples match the manifest")
    return all_samples


def check_fast_subset(spec: str, root: str, samples: Dict[str, dict], workers: int, rep: Report) -> None:
    paths = resolve_shards(spec, root)
    paths = [paths] if isinstance(paths, str) else paths
    with ProcessPoolExecutor(workers) as pool:
        scans = list(pool.map(scan_shard, paths))
    keys = [k for s in scans for k in s["samples"]]
    outside = [k for k in keys if samples.get(k, {}).get("split") != "dev"]
    cells = Counter(f"{corpus_of(s['samples'][k].get('meta', {}))}/{s['samples'][k].get('meta', {}).get('label')}"
                    for s in scans for k in s["samples"])
    if outside or len(keys) != len(set(keys)):
        rep.add("FAIL", "fast_val.subset", f"{len(outside):,} fast-val samples are not dev samples; "
                f"{len(keys) - len(set(keys)):,} duplicates")
    else:
        rep.add("PASS", "fast_val.subset", f"{len(keys):,} samples in {len(paths)} shards, all from dev, "
                f"{len(cells)} (corpus, label) cells")
    rep.sections["fast_val_cells"] = dict(sorted(cells.items()))


def _audio_one(args) -> dict:
    key, shard, offset, size, sr_expected, duration = args
    with open(shard, "rb") as f:
        f.seek(offset)
        data = f.read(size)
    try:
        wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception as e:  # noqa: BLE001
        return {"key": key, "error": repr(e)[:200], "bytes": size}
    x = wav[:, 0]
    peak = float(np.abs(x).max()) if x.size else 0.0
    return {"key": key, "bytes": size, "sr": sr, "channels": wav.shape[1], "seconds": len(x) / sr,
            "duration": duration, "finite": bool(np.isfinite(x).all()), "peak": peak,
            "clip_frac": float((np.abs(x) >= 0.999).mean()) if x.size else 0.0,
            "rms_db": float(20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)) if x.size else -240.0}


def check_audio(df: pd.DataFrame, samples: Dict[str, dict], frac: float, cap: int, sr: int, tol: float,
                max_mbps: float, workers: int, seed: int, rep: Report) -> None:
    keys = sorted(k for k, s in samples.items() if s.get("audio"))
    rng = random.Random(seed)
    pick = rng.sample(keys, min(cap, max(1, int(len(keys) * frac)), len(keys)))
    dur = df.set_index("utt_id")["duration"]
    jobs = [(k, samples[k]["shard"], *samples[k]["audio"][:2], sr, float(dur.get(k, np.nan))) for k in pick]
    jobs.sort(key=lambda j: (j[1], j[2]))  # sequential reads within each shard
    results, t0, read = [], time.monotonic(), 0
    with ProcessPoolExecutor(workers) as pool:
        for i in range(0, len(jobs), 64):
            chunk = list(pool.map(_audio_one, jobs[i:i + 64]))
            results += chunk
            read += sum(r["bytes"] for r in chunk)
            ahead = read / (max_mbps * 2**20) - (time.monotonic() - t0)
            if ahead > 0:
                time.sleep(ahead)  # stay under --max-mbps on shared storage
    errors = [r for r in results if "error" in r]
    ok = [r for r in results if "error" not in r]
    bad = Counter()
    for r in ok:
        bad["sample_rate"] += r["sr"] != sr
        bad["not_mono"] += r["channels"] != 1
        bad["non_finite"] += not r["finite"]
        bad["all_zero"] += r["peak"] == 0.0
        bad["length_mismatch"] += abs(r["seconds"] - r["duration"]) > tol if np.isfinite(r["duration"]) else 0
    bad = {k: int(v) for k, v in bad.items() if v}
    if errors or bad:
        rep.add("FAIL", "audio", f"{len(errors)} undecodable, problems {bad} in {len(results):,} sampled files",
                examples=[e["key"] for e in errors[:5]])
    else:
        rep.add("PASS", "audio", f"{len(results):,} sampled files decode as {sr} Hz mono, finite, non-silent, "
                f"length within {tol} s of the manifest")
    clip = [r for r in ok if r["clip_frac"] > 0.01]
    quiet = [r for r in ok if r["rms_db"] < -60]
    if clip:
        rep.add("WARN", "audio.clipping", f"{len(clip)} sampled files have >1% clipped samples")
    if quiet:
        rep.add("WARN", "audio.near_silent", f"{len(quiet)} sampled files below -60 dBFS RMS",
                examples=[r["key"] for r in quiet[:5]])
    if ok:
        rep.sections["audio_sample"] = {
            "n": len(ok), "rms_db_p5_p50_p95": np.percentile([r["rms_db"] for r in ok], [5, 50, 95]).round(1).tolist(),
            "peak_p50_p99": np.percentile([r["peak"] for r in ok], [50, 99]).round(3).tolist(),
            "abs_len_diff_s_p99": float(np.percentile([abs(r["seconds"] - r["duration"]) for r in ok
                                                       if np.isfinite(r["duration"])] or [0], 99)),
            "read_mb": round(read / 2**20, 1), "seconds": round(time.monotonic() - t0, 1)}


def distribution(df: pd.DataFrame, rep: Report) -> None:
    d = df.assign(hours=df["duration"] / 3600)
    by = d.groupby(["split", "label", "corpus"]).agg(n=("utt_id", "size"), hours=("hours", "sum"),
                                                      dur_median=("duration", "median"))
    rep.sections["by_split_label_corpus"] = {f"{s}/{l}/{c}": {k: round(float(v), 2) for k, v in row.items()}
                                             for (s, l, c), row in by.iterrows()}
    rep.sections["totals"] = {f"{s}/{l}": {"n": int(g.shape[0]), "hours": round(float(g["hours"].sum()), 1)}
                              for (s, l), g in d.groupby(["split", "label"])}
    rep.sections["duration_percentiles_s"] = {s: np.percentile(g["duration"], [1, 10, 50, 90, 99]).round(2).tolist()
                                              for s, g in d.groupby("split")}
    clipped = d["duration"].clip(upper=BUCKETS[-1])
    idx = np.searchsorted(BUCKETS, clipped, side="left").clip(max=len(BUCKETS) - 1)
    hist = pd.crosstab(np.array(BUCKETS)[idx], [d["split"], d["label"]])
    rep.sections["bucket_histogram"] = {str(b): {f"{s}/{l}": int(v) for (s, l), v in row.items()}
                                        for b, row in hist.iterrows()}
    if "language" in d:
        rep.sections["languages_train_spoof_bona"] = (
            d[d["split"].eq("train")].groupby(["language", "label"]).size().unstack(fill_value=0)
            .sort_values("spoof", ascending=False).head(60).to_dict("index"))


def write_report(rep: Report, out_dir: str, args) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "dataset_check.json"), "w") as f:
        json.dump({"args": vars(args), "items": rep.items, "sections": rep.sections}, f, indent=1, default=str)
    lines = [f"# Dataset check: {args.manifest_dir}", "", f"Result: **{'FAIL' if rep.failed else 'PASS'}**", "",
             "| level | check | result |", "|---|---|---|"]
    lines += [f"| {i['level']} | {i['check']} | {i['message']} |" for i in rep.items]
    totals = rep.sections.get("totals", {})
    lines += ["", "## Totals", "", "| split/label | utterances | hours |", "|---|---|---|"]
    lines += [f"| {k} | {v['n']:,} | {v['hours']:,} |" for k, v in totals.items()]
    lines += ["", "## Per corpus", "", "| split/label/corpus | n | hours | median s |", "|---|---|---|---|"]
    lines += [f"| {k} | {int(v['n']):,} | {v['hours']:,.1f} | {v['dur_median']:.2f} |"
              for k, v in rep.sections.get("by_split_label_corpus", {}).items()]
    lines += ["", "## Bucket histogram (ceiling s)", "", "```",
              json.dumps(rep.sections.get("bucket_histogram", {}), indent=0), "```"]
    for key in ("shards_train", "shards_dev", "audio_sample", "duration_percentiles_s"):
        if key in rep.sections:
            lines += ["", f"## {key}", "", "```", json.dumps(rep.sections[key], indent=1, default=str), "```"]
    with open(os.path.join(out_dir, "dataset_check.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest-dir", required=True, help="dir with train.parquet and dev.parquet")
    ap.add_argument("--shard-root", default="")
    ap.add_argument("--train-shards")
    ap.add_argument("--dev-shards")
    ap.add_argument("--fast-val-shards")
    ap.add_argument("--eval-manifest-dir", help="active evaluation suite (*.parquet)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sample-rate", type=int, default=16000)
    ap.add_argument("--max-sec", type=float, default=16.0, help="largest training bucket")
    ap.add_argument("--max-missing-frac", type=float, default=0.0)
    ap.add_argument("--audio-frac", type=float, default=0.002)
    ap.add_argument("--audio-max", type=int, default=5000)
    ap.add_argument("--duration-tol-sec", type=float, default=0.05)
    ap.add_argument("--max-mbps", type=float, default=200.0, help="audio-read throttle (shared storage)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rep = Report()
    df = load_manifests(args.manifest_dir, rep)
    check_manifest(df, rep, args.max_sec)
    if args.eval_manifest_dir:
        check_eval_leakage(df, args.eval_manifest_dir, rep)
    else:
        rep.add("WARN", "eval.leakage", "skipped: no --eval-manifest-dir")
    distribution(df, rep)
    samples = check_shards(df, {"train": args.train_shards, "dev": args.dev_shards}, args.shard_root,
                           args.workers, args.max_missing_frac, rep)
    if args.fast_val_shards:
        check_fast_subset(args.fast_val_shards, args.shard_root, samples, args.workers, rep)
    if samples and args.audio_frac > 0:
        check_audio(df, samples, args.audio_frac, args.audio_max, args.sample_rate, args.duration_tol_sec,
                    args.max_mbps, args.workers, args.seed, rep)
    write_report(rep, args.out_dir, args)
    print(f"{'FAIL' if rep.failed else 'PASS'} -> {args.out_dir}/dataset_check.md")
    sys.exit(1 if rep.failed else 0)


if __name__ == "__main__":
    main()
