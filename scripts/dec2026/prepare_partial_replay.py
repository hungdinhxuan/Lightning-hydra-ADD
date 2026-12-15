"""Index official PartialSpoof train views and write the separate dev scoring list."""

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

import soundfile as sf

RATE = 16000
FIELDS = ("utt_id", "pool", "lang", "label", "corpus", "source", "duration", "shard",
          "offset", "size", "start_sample", "end_sample")


def protocol(root, split):
    path = root / "protocols/PartialSpoof_LA_cm_protocols" / f"PartialSpoof.LA.cm.{split}.trl.txt"
    return {key: (speaker, label) for speaker, key, _, _, label in
            (line.split() for line in path.read_text().splitlines() if line.strip())}


def overlap(regions, start, end):
    return sum(max(0, min(b, end) - max(a, start)) for a, b in regions)


def contextual_window(fake, real, frames, length, rng):
    """Return a window with >=120 ms of fake and >=160 ms of bona fide speech."""
    length = min(frames, length)
    for begin, end in rng.sample(fake, len(fake)):
        lo = max(0, begin - length + 1920)
        hi = min(frames - length, end - 1920)
        if lo > hi:
            continue
        for start in (rng.randint(lo, hi), lo, hi, (lo + hi) // 2):
            stop = start + length
            if overlap(fake, start, stop) >= 1920 and overlap(real, start, stop) >= 2560:
                return start, stop
    return None


def build_train(root, train, out):
    rng = random.Random(1234)
    counts = Counter()
    path = out / "partial_train.tsv"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(FIELDS)
        for key, (_, label) in sorted(train.items()):
            wav = root / "train/con_wav" / f"{key}.wav"
            info = sf.info(wav)
            if info.samplerate != RATE or info.channels != 1:
                raise ValueError(f"Expected 16 kHz mono: {wav}")
            frames = info.frames
            if frames < RATE // 10:
                continue
            nbytes = wav.stat().st_size
            genuine = label == "bonafide"
            views = {"full": (0, frames)} if frames <= 16 * RATE else {}
            length = min(frames, rng.randint(2 * RATE, 6 * RATE))
            if genuine:
                start = rng.randint(0, frames - length)
                views["window"] = (start, start + length)
                if not views.get("full"):
                    views["full"] = (0, 16 * RATE)
            else:
                vad = root / "vad/train" / f"{key}.vad"
                if vad.is_file():
                    spans = {"0": [], "1": []}
                    for line in vad.read_text().splitlines():
                        begin, end, kind = line.split()
                        if kind in spans:
                            spans[kind].append((max(0, round(float(begin) * RATE)),
                                                min(frames, round(float(end) * RATE))))
                    window = contextual_window(spans["0"], spans["1"], frames, length, rng)
                    if window is not None:
                        views["window"] = window
                    if "full" not in views:
                        long_view = contextual_window(spans["0"], spans["1"], frames, 16 * RATE, rng)
                        if long_view is not None:
                            views["full"] = long_view
            for view, (start, end) in views.items():
                if view == "window" and (start, end) == views.get("full"):
                    continue
                y = "bona" if genuine else "spoof"
                writer.writerow((f"{key}.{view}", "partial", "", y, "partialspoof-train", view,
                                 (end - start) / RATE, wav, 0, nbytes, start, end))
                counts[view, y] += 1
    for view in ("full", "window"):
        if min(counts[view, y] for y in ("bona", "spoof")) < 100:
            raise ValueError(f"Insufficient annotated training views: {counts}")
    temporary.replace(path)
    print(dict(counts), flush=True)


def write_dev(root, dev, out):
    with (out / "partial_dev.tsv").open("w") as files, (out / "partial_dev.meta.tsv").open("w") as meta:
        metadata = csv.writer(meta, delimiter="\t")
        metadata.writerow(("key", "label", "speaker"))
        for key, (speaker, label) in sorted(dev.items()):
            wav = root / "dev/con_wav" / f"{key}.wav"
            if not wav.is_file():
                raise FileNotFoundError(wav)
            files.write(f"{key}\t{wav}\n")
            metadata.writerow((key, label, speaker))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("official", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--eval-meta", type=Path, required=True)
    args = parser.parse_args()
    train, dev = (protocol(args.official, split) for split in ("train", "dev"))
    with args.eval_meta.open() as handle:
        test = list(csv.DictReader(handle, delimiter="\t"))
    eval_keys = {row["key"] for row in test}
    eval_speakers = {row["speaker"] for row in test}
    train_speakers = {speaker for speaker, _ in train.values()}
    dev_speakers = {speaker for speaker, _ in dev.values()}
    if train.keys() & dev.keys() or eval_keys & (train.keys() | dev.keys()):
        raise ValueError("PartialSpoof utterance overlap")
    if train_speakers & dev_speakers or eval_speakers & (train_speakers | dev_speakers):
        raise ValueError("PartialSpoof speaker overlap")
    print(f"Disjoint PartialSpoof partitions: train {len(train)}, dev {len(dev)}, eval {len(eval_keys)}", flush=True)
    build_train(args.official, train, args.out)
    write_dev(args.official, dev, args.out)


if __name__ == "__main__":
    main()
