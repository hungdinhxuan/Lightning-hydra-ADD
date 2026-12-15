"""Use existing registry dev audio to build short and Chinese retention checks."""

import argparse
import csv
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.replay_pilot import speech_crop

FULL_SPOOF = {"core:MLAAD_v6", "core:April_Synthesizers", "speechfake", "speechfake_md",
              "asvspoof5", "spoofceleb", "core:FEB_dataset"}


def write_list(out, name, rows):
    with (out / f"{name}.tsv").open("w") as listing, (out / f"{name}.meta.tsv").open("w") as meta:
        metadata = csv.writer(meta, delimiter="\t")
        metadata.writerow(("key", "label"))
        for key, path, label in rows:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
            listing.write(f"{key}\t{path}\n")
            metadata.writerow((key, label))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--registry-dev", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    random.seed(1234)
    with (args.reference / "benchmarks/calibration.tsv").open() as handle:
        files = dict(csv.reader(handle, delimiter="\t"))
    columns = ["utt_id", "label", "language", "raw_path", "group", "duration"]
    chinese = []
    candidates = defaultdict(list)
    for batch in pq.ParquetFile(args.registry_dev).iter_batches(columns=columns):
        for key, label, lang, path, group, duration in zip(*(c.to_pylist() for c in batch.columns)):
            if key not in files:
                continue
            if ((lang or "").lower().startswith(("zh", "cmn"))
                    or re.search(r"/(?:zh|zh-cn|zh_cn|cmn)/", path, re.I)):
                chinese.append((key, files[key], label))
            if duration >= 0.5 and (label == "bona" or group in FULL_SPOOF):
                candidates[label, group].append((key, files[key], label))
    short = []
    audio_root = args.out / "short_dev_audio"
    audio_root.mkdir(exist_ok=True)
    for _, rows in sorted(candidates.items()):
        for key, path, label in random.sample(rows, min(140, len(rows))):
            audio, rate = sf.read(path, dtype="float32")
            wav = audio_root / f"{key}.wav"
            selected = speech_crop(audio, random.randint(rate // 2, rate * 2), rate)
            sf.write(wav, selected, rate)
            short.append((key, wav, label))
    for name, rows in (("short", short), ("Chinese", chinese)):
        counts = Counter(row[2] for row in rows)
        if len(counts) != 2 or min(counts.values()) < 100:
            raise ValueError(f"Insufficient development coverage for {name}: {counts}")
        print(f"{name} dev: {dict(counts)}", flush=True)
    write_list(args.out, "short_dev", short)
    write_list(args.out, "chinese_dev", chinese)


if __name__ == "__main__":
    main()
