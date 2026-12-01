"""Upper bound of a pure prior shift: add one global bias to (bona - spoof) logit, pick the bias
that maximises non-neural acc, report acc per group. python3 bias_ceiling.py SCORES META"""
import sys
import numpy as np

meta = {}
for l in open(sys.argv[2]):
    f, codec, attack, key = l.rstrip("\n").split("\t")
    meta[f] = (codec, key == "bonafide")
d, grp, y = [], [], []
for l in open(sys.argv[1]):
    f, s, b = l.split("\t")
    codec, bona = meta[f.split(".")[0]]
    d.append(float(b) - float(s)); y.append(bona)
    grp.append("no-codec" if codec == "-" else ("neural" if codec in ("C04", "C07") else "other"))
d, y, grp = np.array(d), np.array(y), np.array(grp)
nn = grp != "neural"

def accs(bias):
    p = d + bias >= 0
    out = {}
    for g in ("no-codec", "other", "neural"):
        m = grp == g
        out[g] = (100 * (p[m] == y[m]).mean(), 100 * p[m & y].mean(), 100 * (~p[m & ~y]).mean())
    out["non-neural"] = (100 * (p[nn] == y[nn]).mean(),)
    return out

biases = np.linspace(-15, 15, 601)
best = max(biases, key=lambda b: accs(b)["non-neural"][0])
bestnc = max(biases, key=lambda b: accs(b)["no-codec"][0])
for name, b in (("bias 0 (acc@0.5)", 0.0), ("best bias for non-neural", best), ("best bias for no-codec", bestnc)):
    a = accs(b)
    print(f"{name}: bias={b:+.2f} (P thr={1/(1+np.exp(b)):.3f}) non-neural acc {a['non-neural'][0]:.2f}")
    for g in ("no-codec", "other", "neural"):
        print(f"   {g:9s} acc {a[g][0]:.2f} bona {a[g][1]:.2f} spoof {a[g][2]:.2f}")
