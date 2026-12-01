"""Do bank filters fitted on train attacks fool the model on eval attacks (no codec)? python bank_transfer.py MODEL BANK N"""
import sys
import numpy as np, pandas as pd, soundfile as sf, torch
import rootutils
rootutils.setup_root("/home/hungdx/code/Lightning-hydra-ADD-asv5/src", indicator=".project-root", pythonpath=True)
from src.models.components.xlsr_conformertcm_baseline import Model
from src.data.components.augwrapper import apply_adv_filter

model, bankp, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
bank = [f for f in torch.load(bankp, weights_only=False) if f["spoof_acc_adv"] <= 50 and f["bona_acc_adv"] >= 95]
meta = pd.read_csv("/data/hungdx/asvspoof5_eval_bench/meta_20pct.tsv", sep="\t", names=["f", "codec", "attack", "key"])
meta = meta[meta.codec == "-"]
groups = {a: meta[meta.attack == a].sample(N, random_state=0).f.tolist() for a in ("A17", "A25", "A26")}
groups["bona"] = meta[meta.key == "bonafide"].sample(N, random_state=0).f.tolist()
conf = {"emb_size": 144, "heads": 4, "kernel_size": 31, "n_encoders": 4, "type": "conv", "pooling": "first"}
net = Model(conf, "/home/hungdx/code/Lightning-hydra-ADD/pretrained/xlsr2_300m.pt")
net.load_state_dict(torch.load(model, map_location="cpu", weights_only=False), strict=True)
net.eval().cuda()
rng = np.random.default_rng(0)
rows = []
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    for g, files in groups.items():
        for f in files:
            x = sf.read(f"/data/Datasets/ASVspoof5/release_eval/flac_E_eval/{f}.flac", dtype="float32")[0][:160000]
            b = bank[rng.integers(len(bank))]
            for cond, y in (("clean", x), ("bank", apply_adv_filter(x, b["h"].numpy()))):
                o = net(torch.from_numpy(y)[None].cuda()).float()[0]
                rows.append(dict(group=g, cond=cond, fit_on=b["attack"], s=float(o[1] - o[0])))
df = pd.DataFrame(rows)
df["ok"] = np.where(df.group == "bona", df.s >= 0, df.s < 0) * 100.0
print(f"{len(bank)} usable filters")
print(df.pivot_table(index="group", columns="cond", values="ok").round(1).to_string())
print(df.pivot_table(index="group", columns="cond", values="s", aggfunc="median").round(2).to_string())
