"""Build byte-offset indexes into the local v6 WebDataset shards for the replay pilot."""

import argparse
import csv
import re
import tarfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

PARTIAL = {"had", "partialedit", "llamaps"}
TTS = {"core:FEB_dataset", "core:April_Synthesizers", "core:MLAAD_v6", "speechfake", "speechfake_md"}


def read_offsets(task):
    path, selected = task
    found = []
    with tarfile.open(path, "r:", bufsize=512) as archive:
        for member in archive:
            key, _, suffix = member.name.rpartition(".")
            if suffix in {"flac", "wav"} and key in selected:
                for row in selected.pop(key):
                    found.append((*row, str(path), member.offset_data, member.size))
                if not selected:
                    break
    if selected:
        raise ValueError(f"{path}: missing {len(selected)} selected audio members")
    return found


def candidates(manifest, excluded):
    columns = ["utt_id", "raw_path", "group", "source", "language", "label", "duration"]
    # Release utterance IDs are stable. Use their hash order for capped sampling within each cell.
    cells = defaultdict(list)
    for batch in pq.ParquetFile(manifest).iter_batches(columns=columns):
        for key, path, group, source, lang, label, duration in zip(*(c.to_pylist() for c in batch.columns)):
            if key in excluded or duration is None or label not in {"bona", "spoof"} or duration < 0.1:
                continue
            source = source or group
            replay = group.startswith("core:") or group in {"asvspoof5", "mls_en_asvspoof5"}
            pool = "legacy" if replay else "new"
            bucket = min(16, max(1, round(duration)))
            if group not in PARTIAL or duration <= 16:
                cells[pool, "", label, group, source, bucket].append((key, duration))
            if duration < 0.5 or (label == "spoof" and group not in TTS):
                continue
            language = (lang or "").lower()
            zh = language.startswith(("zh", "cmn")) or bool(re.search(r"/(?:zh|zh-cn|zh_cn|cmn)/", path, re.I))
            cells["short", "zh" if zh else "other", label, group, source, int(duration >= 2)].append((key, duration))
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "dev"], default="train")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--exclude", type=Path, help="One utterance ID per line")
    parser.add_argument("--full-train", action="store_true", help="Index every eligible train utterance")
    args = parser.parse_args()
    if args.full_train and args.split != "train":
        parser.error("--full-train requires the train split")
    root = args.root / "v6.0.0"
    manifest = args.root / f"data/development/manifests/v6.0.0/{args.split}.parquet"
    excluded = set(args.exclude.read_text().splitlines()) if args.exclude else set()
    cells = candidates(manifest, excluded)
    print(f"{len(cells):,} sampling cells", flush=True)
    selected = defaultdict(list)
    for (pool, lang, label, group, source, _), items in sorted(cells.items()):
        # Suppress tiny cells and keep coverage across sources and duration bands.
        floor = 20 if args.split == "train" else 5
        if not args.full_train and len(items) < floor:
            continue
        cap = (240 if pool == "short" else 160) if args.split == "train" else 12
        for key, duration in (items if args.full_train else sorted(items)[:cap]):
            selected[key].append((key, pool, lang, label, group, source, duration))
    print(f"{len(selected):,} distinct utterances selected", flush=True)

    shards = {p.name: p for p in (root / args.split).glob("*/*.tar")}
    by_shard = defaultdict(dict)
    for path in sorted((root / "index").glob(f"{args.split}_*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(columns=["utt_id", "shard_key"]):
            for key, shard in zip(*(c.to_pylist() for c in batch.columns)):
                if key in selected:
                    by_shard[shards[shard]][key] = selected.pop(key)
    if selected:
        raise ValueError(f"{len(selected)} utterances are missing from the registry shard index")
    print(f"Reading offsets from {len(by_shard)} shards", flush=True)
    temp = args.out.with_suffix(".tmp")
    counts = Counter()
    with temp.open("w") as handle, ProcessPoolExecutor(args.workers) as pool:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["utt_id", "pool", "lang", "label", "corpus", "source", "duration", "shard", "offset", "size"])
        for index, rows in enumerate(pool.map(read_offsets, sorted(by_shard.items())), 1):
            writer.writerows(rows)
            counts.update((r[1], r[2], r[3]) for r in rows)
            if index % 25 == 0:
                print(f"Indexed {index}/{len(by_shard)} shards", flush=True)
    print(dict(counts), flush=True)
    temp.replace(args.out)


if __name__ == "__main__":
    main()
