"""Compare the two 4,000-step pilots on identical benchmark rows."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load_scores(path, column):
    with path.open() as handle:
        return {
            row[0]: float(row[column + 1]) - float(row[column])
            for row in csv.reader(handle, delimiter="\t")
        }


def rows_from(path, scores):
    with path.open() as handle:
        return [row for row in csv.DictReader(handle, delimiter="\t") if row["key"] in scores]


def equal_error_rate(values, bona):
    if not bona.any() or bona.all():
        return float("nan")
    order = np.argsort(values)
    sorted_values, sorted_bona = values[order], bona[order]
    # Evaluate each distinct threshold once, then interpolate the crossing.
    end = np.r_[sorted_values[1:] != sorted_values[:-1], True]
    false_reject = np.r_[0, np.cumsum(sorted_bona)[end] / bona.sum()]
    false_accept = np.r_[1, 1 - np.cumsum(~sorted_bona)[end] / (~bona).sum()]
    return float(np.interp(0, false_reject - false_accept, (false_reject + false_accept) / 2))


def metrics(rows, scores, threshold):
    values = np.array([scores[row["key"]] for row in rows])
    bona = np.array([row["label"].lower().startswith("bona") for row in rows])
    b, s = values[bona], values[~bona]
    return (100 * equal_error_rate(values, bona), 100 * np.mean(b >= 0) if len(b) else float("nan"),
            100 * np.mean(s < 0) if len(s) else float("nan"),
            100 * np.mean(b < threshold) if len(b) else float("nan"),
            100 * np.mean(s >= threshold) if len(s) else float("nan"))


def fmt(value):
    return f"{value:.2f}" if np.isfinite(value) else "—"


def benchmark(out, thresholds, name, meta, expected, base, column=1, filters=None):
    paths = [base, out / f"control.{name}.tsv", out / f"replay.{name}.tsv"]
    scores = [load_scores(path, column if i else 1) for i, path in enumerate(paths)]
    common = set.intersection(*(set(s) for s in scores))
    rows = rows_from(meta, common)
    if len(rows) != expected:
        raise ValueError(f"{name}: {len(rows)} common rows, expected {expected}")
    groups = {"All": rows}
    for label, predicate in (filters or {}).items():
        groups[label] = [row for row in rows if predicate(row)]
    return [(name, group, len(data), [metrics(data, s, t) for s, t in zip(scores, thresholds)])
            for group, data in groups.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out / "benchmarks"
    logs = ROOT / "logs"
    ultra = logs / "bench_ultrashort"
    partial = logs / "bench_partialspoof"
    heldout = logs / "bench_heldout"
    thresholds = []
    for model in ("v6", "control", "replay"):
        scores = load_scores(out / f"{model}.calibration.tsv", 1)
        rows = rows_from(out / "calibration.meta.tsv", scores)
        if len(rows) != 11912:
            raise ValueError(f"{model}: {len(rows)} calibration rows, expected 11912")
        bona = sorted(scores[row["key"]] for row in rows if row["label"].startswith("bona"))
        thresholds.append(bona[len(bona) // 100])
    results = []
    for sr, col in (("16", 1), ("8", 3)):
        joined = benchmark(out, thresholds, "chinese", out / "chinese.meta.tsv", 10000, out / f"v6_chinese_{sr}.tsv", col)
        results.extend((f"Chinese {sr} kHz", *r[1:]) for r in joined)
    results += benchmark(out, thresholds, "asv5", out / "asv5.meta.tsv", 20000, out / "v6_asv5.tsv",
                         filters={"C04/C07": lambda r: r["codec"] in {"C04", "C07"}})
    results += benchmark(out, thresholds, "ultrashort", ultra / "meta/full.tsv", 80000, ultra / "out/v6_full.tsv",
                         filters={"VAD 0.5–1 s": lambda r: r["duration_bin"] == "vad_0p5_1p0"})
    results += benchmark(out, thresholds, "partialspoof", partial / "meta.tsv", 71237, partial / "out/v6.tsv")
    results += benchmark(out, thresholds, "heldout", heldout / "meta_local.tsv", 37072, heldout / "out/v6_local.tsv",
                         filters={g: lambda r, group=g: r["dataset"] == group
                                  for g in ("had_test", "partialedit_eval", "elevenlabs_dec2026")})
    print("# Replay pilot benchmarks\n")
    print("Both arms use their step 4,000 checkpoints. Accuracy uses the original 0.5 probability threshold. Benchmark EER interpolates between distinct score thresholds.\n")
    print("Each model uses its own dev threshold for the last two tables, calibrated at 1% bona fide false alarms.\n")
    for index, title in enumerate(("EER (%)", "Bona fide detection at 0.5 (%)", "Spoof detection at 0.5 (%)",
                                   "False alarms at calibrated threshold (%)", "Missed spoof at calibrated threshold (%)")):
        print(f"## {title}\n")
        print("| Benchmark | Group | Rows | v6 original | Control | 40/40/20 |")
        print("|---|---|---:|---:|---:|---:|")
        for dataset, group, n, values in results:
            print(f"| {dataset} | {group} | {n:,} | " + " | ".join(fmt(s[index]) for s in values) + " |")
        print()

    print("## Chinese 8 kHz spoof detection by TTS generator at threshold 0.5 (percent)\n")
    with (out / "chinese.remote.tsv").open() as handle:
        generator = {row[0]: Path(row[1]).parent.name for row in csv.reader(handle, delimiter="\t")}
    chinese_scores = [load_scores(out / filename, col) for filename, col in
                      (("v6_chinese_8.tsv", 1), ("control.chinese.tsv", 3), ("replay.chinese.tsv", 3))]
    chinese_rows = rows_from(out / "chinese.meta.tsv", chinese_scores[0])
    print("| Generator | Rows | v6 original | Control | 40/40/20 |\n|---|---:|---:|---:|---:|")
    for g in sorted(set(generator.values())):
        keys = [r["key"] for r in chinese_rows if r["label"] == "spoof" and generator[r["key"]] == g]
        if not keys:
            continue
        values = [fmt(100 * sum(scores[key] < 0 for key in keys) / len(keys)) for scores in chinese_scores]
        print(f"| {g} | {len(keys)} | " + " | ".join(values) + " |")
    print()

    print("## Shared registry dev at step 4,000\n")
    latest = []
    for arm in ("control", "replay"):
        metric_files = sorted((args.out / arm / "csv").glob("version_*/metrics.csv"),
                              key=lambda path: int(path.parent.name.split("_")[-1]), reverse=True)
        for path in metric_files:
            with path.open() as handle:
                final = next((row for row in csv.DictReader(handle)
                              if row["step"] == "3999" and row.get("val/macro_eer_bal")), None)
            if final:
                latest.append(final)
                break
        else:
            raise ValueError(f"{arm}: step 4,000 dev result missing")
    print("| Metric | Control | 40/40/20 |\n|---|---:|---:|")
    for key in ("macro_eer_bal", "pooled_eer", "eer/core:MLAAD_v6/spoof",
                "eer/core:April_Synthesizers/spoof", "eer/asvspoof5/spoof",
                "eer/cors/bona", "eer/cors/spoof", "eer/speechfake/spoof",
                "eer/spoofceleb/spoof", "eer/add2022/spoof"):
        values = [fmt(100 * float(row.get(f"val/{key}") or "nan")) for row in latest]
        print(f"| {key} | " + " | ".join(values) + " |")
    print()

    logs = sorted((args.out / "replay/csv").glob("version_*/sampling_counts.json"),
                  key=lambda path: int(path.parent.name.split("_")[-1]))
    counts = Counter()
    for log in logs:
        counts.update({k.removeprefix("pilot_pool/"): n for k, n in json.loads(log.read_text()).items()
                       if k.startswith("pilot_pool/")})
    if not counts:
        raise ValueError("Replay utterance counts missing")
    print("## Replay mix by utterances delivered to the optimizer\n")
    if (args.out / "replay-resume.log").is_file() and all(log.parent.name != "version_0" for log in logs):
        print("Exact counts below cover steps 3,001–4,000 after recovery. "
              "Earlier steps have windowed proportions in the original training CSV.\n")
    print("| Group | Utterances | Share |\n|---|---:|---:|")
    for key, n in counts.items():
        print(f"| {key} | {n:,} | {n / counts.total():.2%} |")


if __name__ == "__main__":
    main()
