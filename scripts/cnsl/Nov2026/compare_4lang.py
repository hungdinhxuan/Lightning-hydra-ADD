"""Baseline vs new model on the same rows of the balanced 4-lang benchmark (forgetting gate).

python compare_4lang.py manifest_20pct.csv scores_soxr_rows.csv '<new>/shard*.npz'
Scores are bona fide softmax probabilities; ACC uses 0.5.
"""
import glob
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/hungdx/code/Lightning-hydra-ADD-asv5")
from scripts.eval_metrics_DF import compute_eer  # noqa: E402

sub = pd.read_csv(sys.argv[1], dtype={"speaker": str}).set_index("row_id")
base = pd.read_csv(sys.argv[2], usecols=["dest_path", "s16", "s8"]).set_index("dest_path")
sub["b16"] = base.s16.reindex(sub.dest_path).values
sub["b8"] = base.s8.reindex(sub.dest_path).values
sub["n16"] = np.nan
sub["n8"] = np.nan
for f in sorted(glob.glob(sys.argv[3])):
    d = np.load(f)
    keep = np.isin(d["row_id"], sub.index.values)
    sub.loc[d["row_id"][keep], "n16"] = d["s16"][keep]
    sub.loc[d["row_id"][keep], "n8"] = d["s8"][keep]
bad = sub[["b16", "b8", "n16", "n8"]].isna().any(axis=1)
print(f"rows {len(sub)} unscored {int(bad.sum())}")
m = sub[~bad]


def met(x, col):
    y = x.label.values
    s = x[col].values
    b, sp = s[y == 1], s[y == 0]
    r = {}
    if len(b) and len(sp):
        r["EER"] = compute_eer(b, sp)[0] * 100
    r["ACC"] = ((s >= 0.5) == (y == 1)).mean() * 100
    r["bona"] = (b >= 0.5).mean() * 100 if len(b) else np.nan
    r["spoof"] = (sp < 0.5).mean() * 100 if len(sp) else np.nan
    return r


rows = []
for lang, x in list(m.groupby("language")) + [("ALL", m)]:
    for sr in ("16", "8"):
        b, n = met(x, "b" + sr), met(x, "n" + sr)
        rows.append({"language": lang, "sr": sr + "k", "n": len(x)}
                    | {f"{k}_base": v for k, v in b.items()} | {f"{k}_new": v for k, v in n.items()})
pd.set_option("display.width", 250, "display.float_format", "{:.2f}".format)
L = pd.DataFrame(rows)
cols = ["language", "sr", "n"] + [f"{k}_{t}" for k in ("EER", "ACC", "bona", "spoof") for t in ("base", "new")]
print(L[cols].to_string(index=False))

C = []
for (ds, lang), x in m.groupby(["dataset", "language"]):
    y = x.label == 1
    C.append({"dataset": ds, "language": lang, "n": len(x), "label": "bona" if y.all() else ("spoof" if (~y).all() else "mix"),
              "ACC16_base": ((x.b16 >= 0.5) == y).mean() * 100, "ACC16_new": ((x.n16 >= 0.5) == y).mean() * 100})
C = pd.DataFrame(C)
C["delta"] = C.ACC16_new - C.ACC16_base
print()
print(C.sort_values("delta").to_string(index=False))
