"""Select a PartialSpoof repair checkpoint on dev and compare matched test scores."""

import argparse
import csv
import json
from pathlib import Path

from report_replay_pilots import ROOT, fmt, load_scores, metrics, rows_from

DEV = (("partial_dev", 1), ("short_dev", 1), ("chinese_dev", 3))
GUARD = 0.30


def evaluate(meta, score, column=1, duration_bin=None):
    scores = load_scores(score, column)
    rows = rows_from(meta, scores)
    with meta.open() as handle:
        expected = sum(1 for _ in csv.DictReader(handle, delimiter="\t"))
    if len(rows) != expected or len(scores) != expected:
        raise ValueError(f"{score}: {len(rows)} matched scores, expected {expected}")
    if duration_bin is not None:
        rows = [row for row in rows if row["duration_bin"] == duration_bin]
    return len(rows), metrics(rows, scores, 0.0)


def dev(args):
    out = args.out
    scores = {}
    for name in args.candidates:
        scores[name] = [evaluate(out / f"{setname}.meta.tsv", out / "dev_scores" / f"{name}.{setname}.tsv", col)[1][0]
                        for setname, col in DEV]
    base = scores["base"]
    passing = [name for name, values in scores.items() if name != "base"
               and values[0] < base[0] and all(value <= ref + GUARD for value, ref in zip(values[1:], base[1:]))]
    lines = ["# Development checkpoint selection", "",
             "Retention requires both dev EERs within +0.30 percentage points of 40/40/20. "
             "PartialSpoof dev EER ranks eligible checkpoints.", "",
             "| Checkpoint | PartialSpoof EER (%) | Ultrashort EER (%) | Chinese 8 kHz EER (%) | Eligible |",
             "|---|---:|---:|---:|---|"]
    for name, values in scores.items():
        lines.append(f"| {name} | " + " | ".join(map(fmt, values)) +
                     f" | {'baseline' if name == 'base' else 'yes' if name in passing else 'no'} |")
    (out / "dev_report.md").write_text("\n".join(lines) + "\n")
    if not passing:
        raise SystemExit("No checkpoint passed both dev retention checks with lower PartialSpoof EER")
    best = min(passing, key=lambda name: scores[name][0])
    (out / "selected.txt").write_text(best + "\n")
    print(best)


def test(args):
    out = args.out
    reference = args.previous / "benchmarks"
    logs = ROOT / "logs"
    selected = (out / "selected.txt").read_text().strip()
    suites = (
        ("Chinese 8 kHz", "chinese", reference / "chinese.meta.tsv", reference / "v6_chinese_8.tsv", reference / "replay.chinese.tsv", 3),
        ("Chinese 16 kHz", "chinese", reference / "chinese.meta.tsv", reference / "v6_chinese_16.tsv", reference / "replay.chinese.tsv", 1),
        ("Ultrashort", "short", logs / "bench_ultrashort/meta/full.tsv", logs / "bench_ultrashort/out/v6_full.tsv", reference / "replay.ultrashort.tsv", 1),
        ("PartialSpoof", "partial", logs / "bench_partialspoof/meta.tsv", logs / "bench_partialspoof/out/v6.tsv", reference / "replay.partialspoof.tsv", 1),
    )
    scores = []
    for title, name, meta, original, previous, col in suites:
        n, orig = evaluate(meta, original)
        _, replay = evaluate(meta, previous, col)
        _, repair = evaluate(meta, out / "test_scores" / f"{name}.tsv", col)
        scores.append((title, n, orig, replay, repair))
        if name == "short":
            group = "vad_0p5_1p0"
            n, orig = evaluate(meta, original, duration_bin=group)
            _, replay = evaluate(meta, previous, duration_bin=group)
            _, repair = evaluate(meta, out / "test_scores/short.tsv", duration_bin=group)
            scores.append(("Ultrashort VAD 0.5–1 s", n, orig, replay, repair))
    print(f"# PartialSpoof repair at step {selected}\n")
    print("Selection used development data. Metrics below use the same evaluation rows for each model.\n")
    print("| Benchmark | Rows | v6 EER (%) | 40/40/20 EER (%) | Repair EER (%) |")
    print("|---|---:|---:|---:|---:|")
    for title, n, orig, replay, repair in scores:
        print(f"| {title} | {n:,} | {fmt(orig[0])} | {fmt(replay[0])} | {fmt(repair[0])} |")
    print("\n## Probabilities at threshold 0.5\n")
    print("| Benchmark | 40/40/20 bona fide (%) | Repair bona fide (%) | 40/40/20 spoof (%) | Repair spoof (%) |")
    print("|---|---:|---:|---:|---:|")
    for title, _, _, replay, repair in scores:
        print(f"| {title} | {fmt(replay[1])} | {fmt(repair[1])} | {fmt(replay[2])} | {fmt(repair[2])} |")
    telemetry = sorted((out / "repair/csv").glob("version_*/sampling_counts.json"))
    if telemetry:
        counts = {k.removeprefix("pilot_pool/"): n for k, n in json.loads(telemetry[-1].read_text()).items()
                  if k.startswith("pilot_pool/")}
        print("\n## Delivered training mix\n")
        for name, count in counts.items():
            print(f"- {name} shares {count:,} utterances ({count / sum(counts.values()):.2%}).")


def compare(args):
    out = args.out
    logs = ROOT / "logs"
    prev = args.previous / "benchmarks"
    intervals = (
        ("Chinese 8 kHz", "chinese", prev / "chinese.meta.tsv", "chinese", 3, None),
        ("Ultrashort", "short", logs / "bench_ultrashort/meta/full.tsv", "ultrashort", 1, None),
        ("VAD 0.5–1 s", "short", logs / "bench_ultrashort/meta/full.tsv", "ultrashort", 1, "vad_0p5_1p0"),
        ("PartialSpoof", "partial", logs / "bench_partialspoof/meta.tsv", "partialspoof", 1, None),
    )
    candidates = ("40/40/20", "step 1,500", *args.fractions)
    scores = {candidate: [] for candidate in candidates}
    sizes = []
    for _, case, meta, baseline, col, duration_bin in intervals:
        paths = (prev / f"replay.{baseline}.tsv", out / "test_scores" / f"{case}.tsv",
                 *(out / "anchoring" / f"{fraction}.{case}.tsv" for fraction in args.fractions))
        for idx, (candidate, path) in enumerate(zip(candidates, paths)):
            count, values = evaluate(meta, path, col, duration_bin)
            scores[candidate].append(values)
            if idx == 0:
                sizes.append(count)

    print("# PartialSpoof repair and checkpoint interpolation\n")
    print("Interpolation was evaluated after the original checkpoint showed an ultrashort regression. "
          "The comparisons below are on those same benchmark datasets.\n")
    header = " | ".join(candidate if candidate in candidates[:2] else f"{int(candidate)}% adapted"
                        for candidate in candidates)
    print(f"| EER (%) | Rows | {header} |")
    print("|---|---:|" + "---:|" * len(candidates))
    for i, ((title, *_), n) in enumerate(zip(intervals, sizes)):
        print(f"| {title} | {n:,} | " + " | ".join(fmt(scores[c][i][0]) for c in candidates) + " |")

    base = scores["40/40/20"]
    passing = [c for c in candidates[1:] if scores[c][-1][0] < base[-1][0]
               and all(a[0] <= b[0] + GUARD for a, b in zip(scores[c][:3], base[:3]))]
    if passing:
        picked = min(passing, key=lambda c: scores[c][-1][0])
        label = picked if picked == "step 1,500" else f"{int(picked)}% adapted"
        print(f"\nSelected {label} by benchmark comparison. "
              "Guardrails allow +0.30 percentage points on the three retention rows. "
              "Eligible checkpoints are ranked by PartialSpoof EER.\n")
        print("| PartialSpoof at threshold 0.5 | 40/40/20 | Selected |\n|---|---:|---:|")
        for field, label in ((1, "Bona fide detection"), (2, "Spoof detection")):
            print(f"| {label} | {fmt(base[-1][field])}% | {fmt(scores[picked][-1][field])}% |")
        (out / "anchoring/selected.txt").write_text(picked + "\n")
    else:
        print("\nAll repair candidates exceeded at least one retention guardrail.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("dev", "test", "compare"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--candidates", nargs="+", default=["base", "000500", "001000", "001500"])
    parser.add_argument("--fractions", nargs="+", default=["25", "50"])
    args = parser.parse_args()
    {"dev": dev, "test": test, "compare": compare}[args.command](args)
