"""Score each clip at 16 kHz and at simulated 8 kHz (16k -> 8k -> 16k) with the May 21 model.

Full-length, batch 1. Output: npz with row_id, s16, s8 (bonafide softmax prob), cropped flag.
"""
import argparse, time
import numpy as np, pandas as pd, soundfile as sf, soxr, torch
import rootutils

rootutils.setup_root("/home/hungdx/code/Lightning-hydra-ADD/src", indicator=".project-root", pythonpath=True)
from src.models.components.xlsr_conformertcm_baseline import Model

ap = argparse.ArgumentParser()
ap.add_argument("--manifest"); ap.add_argument("--output"); ap.add_argument("--device", default="cuda:0")
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1)
ap.add_argument("--model", required=True); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=6)
a = ap.parse_args()

df = pd.read_csv(a.manifest, usecols=lambda c: c in ("dest_path", "row_id"))
if "row_id" in df: df = df.set_index("row_id")  # subset manifests keep the full-manifest row index
if a.limit: df = df.sample(a.limit, random_state=0).sort_index()
df = df.iloc[a.shard::a.num_shards]
rid = df.index.values; paths = df.dest_path.values
MAXLEN = 3_190_000  # 199.4 s; Conformer positional_emb holds 10000 frames (~200 s)


class DS(torch.utils.data.Dataset):
    def __len__(self): return len(paths)

    def __getitem__(self, i):
        try:
            # soxr (HQ default) to match the registry preprocessing the model was trained/evaluated on;
            # torchaudio's resampler shifts 16k spoof accuracy by ~5 pts on 22.05 kHz MLAAD.
            a, sr = sf.read(paths[i], dtype="float32", always_2d=True); a = a.mean(1)
            if sr != 16000: a = soxr.resample(a, sr, 16000)
            cropped = len(a) > MAXLEN; a = a[:MAXLEN]
            a8 = soxr.resample(soxr.resample(a, 16000, 8000), 8000, 16000)
            return i, torch.from_numpy(np.ascontiguousarray(a)), torch.from_numpy(np.ascontiguousarray(a8)), cropped
        except Exception as e:
            print("LOAD FAIL", paths[i], repr(e)[:120], flush=True)
            return i, None, None, False


dl = torch.utils.data.DataLoader(DS(), batch_size=None, num_workers=a.workers, prefetch_factor=8)
conf = {"emb_size": 144, "heads": 4, "kernel_size": 31, "n_encoders": 4, "type": "conv", "pooling": "first"}
m = Model(conf, "/home/hungdx/code/Lightning-hydra-ADD/pretrained/xlsr2_300m.pt")
m.load_state_dict(torch.load(a.model, map_location="cpu", weights_only=False), strict=True)
m.eval().to(a.device)

s16 = np.full(len(paths), np.nan, np.float32); s8 = s16.copy(); cr = np.zeros(len(paths), bool)
def save(): np.savez_compressed(a.output, row_id=rid, s16=s16, s8=s8, cropped=cr)
def score(w): return float(torch.softmax(m(w[None].to(a.device)).float(), -1)[0, 1])

t0 = time.time()
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    for n, (i, w, w8, c) in enumerate(dl):
        cr[i] = c
        if w is not None:
            try: s16[i] = score(w); s8[i] = score(w8)
            except Exception as e: print("FORWARD FAIL", paths[i], len(w), repr(e)[:120], flush=True)
        if (n + 1) % 5000 == 0: print(n + 1, len(paths), f"{(n + 1) / (time.time() - t0):.1f}/s", flush=True); save()
save(); print("done; failed16:", int(np.isnan(s16).sum()), "failed8:", int(np.isnan(s8).sum()), f"{len(paths) / (time.time() - t0):.1f}/s", flush=True)
