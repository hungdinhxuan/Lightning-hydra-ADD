"""base vs 2d ep0 on Gottingen / ACMCCS eval / Kipot eval. Scores: rel \t spoof_logit \t bona_logit.
acc@0.5 = bona_logit >= spoof_logit. EER on (bona - spoof)."""
import glob
from collections import defaultdict
import numpy as np
import pandas as pd

W = "/home/hungdx/eval_ep0_dec01"
DS = {"gottingen": "Gottingen 2026 eval subset", "acmccs_eval": "DSD-Corpus-ACMCCS (eval)", "kipot_eval": "KIPoT 2026 (eval)"}


def eer(b, s):
    if len(b) == 0 or len(s) == 0:
        return float("nan")
    x = np.concatenate([b, s]); y = np.concatenate([np.ones(len(b)), np.zeros(len(s))])
    o = np.argsort(x, kind="mergesort"); y = y[o]
    frr = np.concatenate([[0], np.cumsum(y)]) / len(b)
    far = 1 - np.concatenate([[0], np.cumsum(1 - y)]) / len(s)
    i = np.argmin(np.abs(frr - far))
    return 100 * (frr[i] + far[i]) / 2


def scores(m, ds):
    d = {}
    for f in glob.glob(f"{W}/out/{m}/{ds}/*_single_output.txt"):
        for line in open(f):
            p = line.rstrip("\n").split("\t")
            if len(p) == 3:
                d[p[0]] = float(p[2]) - float(p[1])
    return d


acm = pd.read_csv("/data/mdt_paper/DSD-Corpus-ACMCCS/DSD_corpus_v1.csv").set_index("Utterence name (file name)")


def group(ds, rel, label):
    if ds == "gottingen":
        return rel.split("/")[0]
    if ds == "kipot_eval":
        return rel.split("/")[2]
    r = acm.loc[rel] if rel in acm.index else None
    return f"{label}: {r['group']}" if r is not None else f"{label}: ?"


def stats(b, s):
    b, s = np.asarray(b), np.asarray(s)
    n = len(b) + len(s)
    return dict(eer=eer(b, s), acc=100 * ((b >= 0).sum() + (s < 0).sum()) / n,
                bacc=100 * np.mean(b >= 0) if len(b) else float("nan"),
                sacc=100 * np.mean(s < 0) if len(s) else float("nan"), nb=len(b), ns=len(s))


f = lambda v: "—" if v != v else f"{v:.2f}"
summary, detail = [], []
for ds, title in DS.items():
    pf = f"{W}/protocols/{ds}_noshort.txt" if ds == "kipot_eval" else f"{W}/protocols/{ds}.txt"
    rows = [l.rsplit(maxsplit=2) for l in open(pf) if l.strip()]
    S = {m: scores(m, ds) for m in ("base", "ep0")}
    miss = {m: sum(r[0] not in S[m] for r in rows) for m in S}
    G = {m: defaultdict(lambda: ([], [])) for m in S}
    for rel, _, lab in rows:
        for m in S:
            if rel in S[m]:
                for g in ("ALL", group(ds, rel, lab)):
                    G[m][g][lab == "spoof"].append(S[m][rel])
    st = {m: {g: stats(*v) for g, v in G[m].items()} for m in S}
    a, e = st["base"]["ALL"], st["ep0"]["ALL"]
    summary.append(f"| {title} | {a['nb']:,} | {a['ns']:,} | {f(a['eer'])} → **{f(e['eer'])}** | {f(a['acc'])} → **{f(e['acc'])}** | "
                   f"{f(a['bacc'])} → **{f(e['bacc'])}** | {f(a['sacc'])} → **{f(e['sacc'])}** |")
    detail.append(f"\n### {title} (missing scores: base {miss['base']}, ep0 {miss['ep0']})\n")
    detail.append("| Group | #bona | #spoof | EER % | Acc@0.5 % | Bona-acc % | Spoof-acc % |\n|---|---|---|---|---|---|---|")
    for g in sorted(st["base"], key=lambda k: (k != "ALL", k)):
        a, e = st["base"][g], st["ep0"].get(g, stats([], []))
        detail.append(f"| {g} | {a['nb']:,} | {a['ns']:,} | {f(a['eer'])} → **{f(e['eer'])}** | {f(a['acc'])} → **{f(e['acc'])}** | "
                      f"{f(a['bacc'])} → **{f(e['bacc'])}** | {f(a['sacc'])} → **{f(e['sacc'])}** |")
print("### Summary (May_21 baseline → 2d epoch_000)\n")
print("| Dataset | #bona | #spoof | EER % | Acc@0.5 % | Bona-acc % | Spoof-acc % |\n|---|---|---|---|---|---|---|")
print("\n".join(summary)); print("\n".join(detail))
