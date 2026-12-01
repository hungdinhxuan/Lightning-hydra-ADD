import sys, numpy as np
sys.path.insert(0, "/data/hungdx/asvspoof5_eval_bench")
from asv5_breakdown import eer
HARD = {"A18", "A19", "A20", "A27", "A30", "A32", "A23", "A31"}
meta = {}
for l in open(sys.argv[2]):
    f, c, a, k = l.rstrip("\n").split("\t"); meta[f] = (c, a, k)
rows = []
for l in open(sys.argv[1]):
    f, s, b = l.split("\t"); c, a, k = meta[f.split(".")[0]]
    g = "no-codec" if c == "-" else ("neural" if c in ("C04", "C07") else "other")
    rows.append((g, a, k == "bonafide", float(b) - float(s)))
for g in ("no-codec", "other", "neural"):
    bona = np.array([d for gg, a, k, d in rows if gg == g and k])
    for name, sel in (("easy", lambda a: a not in HARD), ("hard", lambda a: a in HARD)):
        sp = np.array([d for gg, a, k, d in rows if gg == g and not k and sel(a)])
        print(f"{g:9s} {name}: EER {eer(bona, sp)[0]:6.2f}  n_spoof {len(sp)}")
