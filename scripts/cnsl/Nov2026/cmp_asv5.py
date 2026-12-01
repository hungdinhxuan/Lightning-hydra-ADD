"""Compare two ASVspoof5 score files by group: full set, excl. neural codec, neural only, no-codec, classic codec, per codec, per attack."""
import sys
from collections import defaultdict
import os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # asv5_breakdown.py sits beside this file
from asv5_breakdown import eer

def load(f):
    d = {}
    for line in open(f):
        p = line.rstrip("\n").split("\t")
        if len(p) == 3:
            d[p[0].rsplit("/", 1)[-1].rsplit(".", 1)[0]] = float(p[2]) - float(p[1])
    return d

def auc(b, s):
    x = np.concatenate([b, s]); r = x.argsort().argsort() + 1
    return 100 * (r[:len(b)].sum() - len(b) * (len(b) + 1) / 2) / (len(b) * len(s))

def stats(b, s):
    b, s = np.asarray(b), np.asarray(s)
    e, _ = eer(b, s)
    acc = 100 * ((b >= 0).sum() + (s < 0).sum()) / (len(b) + len(s))
    return dict(EER=e, AUC=auc(b, s), acc=acc, bacc=100 * np.mean(b >= 0), sacc=100 * np.mean(s < 0))

meta = [l.rstrip("\n").split("\t") for l in open(os.environ.get("META", "/data/hungdx/asvspoof5_eval_bench/meta_20pct.tsv"))]
S = {"base": load(sys.argv[1]), "ep0": load(sys.argv[2])}
NEU = ("C04", "C07")
def grp(name, pred):
    out = {}
    for m, sc in S.items():
        b = [sc[f] for f, c, a, k in meta if pred(c, a) and k == "bonafide"]
        s = [sc[f] for f, c, a, k in meta if pred(c, a) and k == "spoof"]
        out[m] = stats(b, s)
    return out, len(b), len(s)

def table(rows, title):
    print(f"\n### {title}\n")
    print("| Subset | #bona | #spoof | EER % base → ep0 | AUC % base → ep0 | Acc@0.5 % base → ep0 | Bona-acc % base → ep0 | Spoof-acc % base → ep0 |")
    print("|---|---|---|---|---|---|---|---|")
    for name, pred in rows:
        o, nb, ns = grp(name, pred)
        cell = lambda k: f"{o['base'][k]:.2f} → **{o['ep0'][k]:.2f}**"
        print(f"| {name} | {nb:,} | {ns:,} | " + " | ".join(cell(k) for k in ("EER", "AUC", "acc", "bacc", "sacc")) + " |")

table([("Full eval (incl. neural codec)", lambda c, a: True),
       ("Excl. neural codec (C04, C07)", lambda c, a: c not in NEU),
       ("Neural codec only (C04, C07)", lambda c, a: c in NEU),
       ("No codec", lambda c, a: c == "-"),
       ("Classic codecs (C01-03, C05-06, C08-11)", lambda c, a: c != "-" and c not in NEU)], "Summary")
codecs = sorted({c for _, c, _, _ in meta})
table([(f"{c}{' (neural)' if c in NEU else ''}", (lambda cc: lambda c, a: c == cc)(c)) for c in codecs], "Per codec")

print("\n### Per attack: spoof detected @0.5 (%)\n")
print("| Attack | Full: base → ep0 | Excl. neural: base → ep0 | Neural only: base → ep0 |\n|---|---|---|---|")
for at in sorted({a for _, _, a, k in meta if k == "spoof"}):
    cells = []
    for pred in (lambda c: True, lambda c: c not in NEU, lambda c: c in NEU):
        v = {m: 100 * np.mean([sc[f] < 0 for f, c, a, k in meta if a == at and pred(c)]) for m, sc in S.items()}
        cells.append(f"{v['base']:.2f} → **{v['ep0']:.2f}**")
    print(f"| {at} | " + " | ".join(cells) + " |")
