"""Capacity vs generalisation check for arm 2b.

Scores the 2b novel pool with the base (May21) and the 2b merged model, full length capped at 10 s
(the eval single mode), on four conditions:
  train_clean / train_codec : A01-A08 + bona fide 2b trained on (codec = one seeded telephony pass)
  dev_clean   / dev_codec   : A09-A16 + bona fide 2b never trained on (the 2b val files)
If 2b still errs on train_codec, the adapter cannot fit the codec channel (capacity); if it fits
train_codec but not dev / ASVspoof5 eval, the gap is generalisation.

python fit_diag.py OUT.csv N_PER_CLASS
"""
import sys, os, zlib, random
import numpy as np, pandas as pd, soundfile as sf, torch
import rootutils

rootutils.setup_root("/home/hungdx/code/Lightning-hydra-ADD-asv5/src", indicator=".project-root", pythonpath=True)
from src.models.components.xlsr_conformertcm_baseline import Model
from src.data.components import telephony_codec as tc
from scripts.eval_metrics_DF import compute_eer

ROOT = "/data/hungdx/asv5_cl/root/"
OUT, N = sys.argv[1], int(sys.argv[2])
MAXLEN = 160000
meta = {}
for t in ("ASVspoof5.train.tsv", "ASVspoof5.dev.track_1.tsv"):
    for l in open("/data/Datasets/ASVspoof5/" + t):
        p = l.split(); meta[p[1]] = p[7]
proto = [l.split() for l in open("/data/hungdx/asv5_cl/protocols/novel_protocol.txt")]
rng = random.Random(0)
rows = []
for split, sub in (("train", "train/"), ("dev", "dev/")):
    for key in ("bonafide", "spoof"):
        cand = [p[0] for p in proto if f"/{sub}" in p[0] and p[2] == key]
        for path in rng.sample(cand, N):
            utt = os.path.basename(path)[:-4]
            for cond in ("clean", "codec"):
                rows.append(dict(split=split, cond=cond, key=key, utt=utt, attack=meta[utt], path=path))
df = pd.DataFrame(rows)


class DS(torch.utils.data.Dataset):
    def __len__(self): return len(df)

    def __getitem__(self, i):
        r = df.iloc[i]
        codec = ""
        if r.split == "dev" and r.cond == "codec":
            x, _ = sf.read(ROOT + r.path.replace("/dev/", "/dev_codec/").replace(".wav", "_tc.wav"), dtype="float32")
            codec = "dev_codec_file"
        else:
            x, _ = sf.read(ROOT + r.path, dtype="float32")
            if r.cond == "codec":
                g = np.random.default_rng(zlib.crc32(r.utt.encode()))
                codec = str(g.choice(list(tc.CODECS))); br = int(g.choice(tc.CODECS[codec]["bitrates"]))
                x, _ = tc.telephony_augment(x, 16000, codec, br, tc.draw_network(g), g)
        return i, torch.from_numpy(np.ascontiguousarray(x[:MAXLEN], dtype=np.float32)), codec


conf = {"emb_size": 144, "heads": 4, "kernel_size": 31, "n_encoders": 4, "type": "conv", "pooling": "first"}
models = {"base": "/home/hungdx/code/Lightning-hydra-ADD-asv5/pretrained/May_21_2026_TCM_MDT.pt",
          "2b": "/data/hungdx/asv5_cl/eval/2b_20261130-1754/merged.pt"}
nets = {}
for k, p in models.items():
    m = Model(conf, "/home/hungdx/code/Lightning-hydra-ADD/pretrained/xlsr2_300m.pt")
    sd = torch.load(p, map_location="cpu", weights_only=False)
    m.load_state_dict({kk.replace("module.", "").replace("_orig_mod.", ""): v for kk, v in sd.items()}, strict=True)
    nets[k] = m.eval().cuda()
for k in nets: df[k] = np.nan
df["codec"] = ""
dl = torch.utils.data.DataLoader(DS(), batch_size=None, num_workers=12, prefetch_factor=4)
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    for n, (i, w, codec) in enumerate(dl):
        df.at[i, "codec"] = codec
        for k, m in nets.items():
            o = m(w[None].cuda()).float()[0]
            df.at[i, k] = float(o[1] - o[0])  # bona - spoof logit
        if (n + 1) % 1000 == 0: print(n + 1, len(df), flush=True)
df.to_csv(OUT, index=False)


def stats(x, col):
    b, s = x[x.key == "bonafide"][col].values, x[x.key == "spoof"][col].values
    return dict(EER=100 * compute_eer(b, s)[0], bona_err=100 * (b < 0).mean(), spoof_err=100 * (s >= 0).mean(),
                spoof_med=np.median(s), bona_med=np.median(b))


out = []
for (sp, cond), x in df.groupby(["split", "cond"], sort=False):
    for k in nets:
        out.append(dict(split=sp, cond=cond, model=k, **stats(x, k)))
pd.set_option("display.width", 200, "display.float_format", "{:.2f}".format)
print(pd.DataFrame(out).to_string(index=False))
print("\nper attack spoof_err % (logit>=0):")
print(df[df.key == "spoof"].groupby(["split", "cond", "attack"])[list(nets)].apply(lambda g: (g >= 0).mean() * 100).unstack("cond").round(1).to_string())
print("\ntrain_codec per codec (2b):")
tcx = df[(df.split == "train") & (df.cond == "codec")]
print(tcx.groupby("codec").apply(lambda g: pd.Series(stats(g, "2b"))).round(2).to_string())
