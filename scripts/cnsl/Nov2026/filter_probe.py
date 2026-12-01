"""Do random (non-adversarial) filters push easy ASVspoof5 spoof toward bona fide like Malafide/Malacopula do?

Eval no-codec files: bona fide + the AT parents (A17, A22, A25, A26), each under one seeded random filter
per condition; the AT children (A18, A27, A31, A32) unfiltered for reference. Base and 2b models,
full length capped at 10 s. Score = bona - spoof logit; spoof_acc = score < 0.

python filter_probe.py OUT.csv N_PER_ATTACK
"""
import sys, zlib
import numpy as np, pandas as pd, soundfile as sf, torch
from scipy.signal import firwin2, fftconvolve
import rootutils

rootutils.setup_root("/home/hungdx/code/Lightning-hydra-ADD-asv5/src", indicator=".project-root", pythonpath=True)
from src.models.components.xlsr_conformertcm_baseline import Model

OUT, N = sys.argv[1], int(sys.argv[2])
AUD = "/data/Datasets/ASVspoof5/release_eval/flac_E_eval/"
PARENTS, CHILDREN = ["A17", "A22", "A25", "A26"], ["A18", "A27", "A31", "A32"]
meta = pd.read_csv("/data/hungdx/asvspoof5_eval_bench/meta_20pct.tsv", sep="\t", names=["f", "codec", "attack", "key"])
meta = meta[meta.codec == "-"]
pick = lambda q: meta.query(q).sample(N, random_state=0)
bona = pick("key == 'bonafide'").assign(attack="bona")
parents = pd.concat([pick(f"attack == '{a}'") for a in PARENTS])
children = pd.concat([pick(f"attack == '{a}'") for a in CHILDREN])
CONDS = ["none", "eq6", "eq12", "fir129", "fir513", "hammer"]
rows = [dict(f=r.f, attack=r.attack, key=r.key, cond=c) for d in (bona, parents) for r in d.itertuples() for c in CONDS]
rows += [dict(f=r.f, attack=r.attack, key=r.key, cond="none") for r in children.itertuples()]
df = pd.DataFrame(rows)


def eq(g, db):
    """Smooth random EQ: gains (+-db) at 12 log-spaced points, linear-phase FIR."""
    f = np.r_[0, np.geomspace(60, 7800, 12), 8000] / 8000
    gain = 10 ** (g.uniform(-db, db, len(f)) / 20)
    return firwin2(513, f, gain)


def rand_fir(g, n):
    """Unconstrained random FIR, like an untrained Malafide filter: delta + decaying Gaussian taps."""
    h = g.normal(0, 1, n) * np.exp(-np.arange(n) / (n / 4))
    h[0] += 3.0
    return h


def apply(x, cond, g):
    if cond == "none":
        return x
    if cond == "hammer":  # Hammerstein, like Malacopula: sum_k h_k * x^k, k = 1..3
        y = sum(fftconvolve(x ** k, rand_fir(g, 129) * (1.0 if k == 1 else 0.3 / k), mode="same") for k in (1, 2, 3))
    elif cond.startswith("eq"):
        y = fftconvolve(x, eq(g, int(cond[2:])), mode="same")
    else:
        y = fftconvolve(x, rand_fir(g, int(cond[3:])), mode="same")
    return (y * np.sqrt(np.mean(x ** 2) / (np.mean(y ** 2) + 1e-12))).astype(np.float32)  # keep RMS


class DS(torch.utils.data.Dataset):
    def __len__(self): return len(df)

    def __getitem__(self, i):
        r = df.iloc[i]
        x, _ = sf.read(AUD + r.f + ".flac", dtype="float32")
        x = x[:160000]
        g = np.random.default_rng(zlib.crc32((r.f + r.cond).encode()))
        return i, torch.from_numpy(np.clip(apply(x, r.cond, g), -1, 1))


conf = {"emb_size": 144, "heads": 4, "kernel_size": 31, "n_encoders": 4, "type": "conv", "pooling": "first"}
nets = {}
for k, p in {"base": "/home/hungdx/code/Lightning-hydra-ADD-asv5/pretrained/May_21_2026_TCM_MDT.pt",
             "2b": "/data/hungdx/asv5_cl/eval/2b_20261130-1754/merged.pt"}.items():
    m = Model(conf, "/home/hungdx/code/Lightning-hydra-ADD/pretrained/xlsr2_300m.pt")
    sd = torch.load(p, map_location="cpu", weights_only=False)
    m.load_state_dict({kk.replace("module.", "").replace("_orig_mod.", ""): v for kk, v in sd.items()}, strict=True)
    nets[k] = m.eval().cuda()
    df[k] = np.nan
dl = torch.utils.data.DataLoader(DS(), batch_size=None, num_workers=12, prefetch_factor=4)
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    for n, (i, w) in enumerate(dl):
        for k, m in nets.items():
            o = m(w[None].cuda()).float()[0]
            df.at[i, k] = float(o[1] - o[0])
        if (n + 1) % 2000 == 0: print(n + 1, len(df), flush=True)
df.to_csv(OUT, index=False)

pd.set_option("display.width", 220, "display.float_format", "{:.1f}".format)
for k in nets:
    print(f"\n### {k}: % classified spoof (score<0) for spoof rows, % bona (score>=0) for bona; median score")
    acc = df.assign(ok=np.where(df.key == "bonafide", df[k] >= 0, df[k] < 0) * 100.0)
    t = acc.pivot_table(index="attack", columns="cond", values="ok", aggfunc="mean")[["none"] + [c for c in CONDS if c != "none"]]
    print(t.to_string())
    print(acc.pivot_table(index="attack", columns="cond", values=k, aggfunc="median")[t.columns].to_string())
