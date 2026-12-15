#!/usr/bin/env python3
"""Score a list of audio files with a dec2026 HF-XLS-R + MaskedConformerTCM checkpoint (benchmarks only).

Input  --list: TSV ``key<TAB>abs_path`` (one file per line).
Output --out : TSV ``key<TAB>spoof_logit<TAB>bona_logit`` (the TRT run_benchmark.py format, so the
existing compare scripts read it); with ``--sim8k`` two more columns score the 16k->8k->16k copy.
Appends and skips keys already in --out, so an interrupted run resumes.

Full length (cropped at 199 s, the positional table), soxr resampling to 16 kHz (the registry
preprocessing; torchaudio's resampler biases spoof accuracy), bf16 autocast. Files are grouped by
length into padded batches; the model masks padding, so a batch scores like batch size 1.

  python scripts/dec2026/score_list.py --ckpt averaged_top5.ckpt --list x.tsv --out x.scores.tsv \
      --device cuda:1 --shard 0 --num-shards 3
"""

import argparse
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import soxr  # noqa: E402
import torch  # noqa: E402
import rootutils  # noqa: E402

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

SR = 16000
MAXLEN = 3_190_000  # 199.4 s; positional table holds 10000 frames
MINLEN = 1600       # shorter clips are zero-padded (the conv front-end needs >= 400 samples)


def load_tcm_mdt(ckpt: str, repo: str, ssl: str, device: str):
    """Pre-dec2026 baseline (fairseq XLS-R + Conformer-TCM, raw state_dict such as Nov_2026_TCM_MDT.pt),
    imported from a checkout of the main repo. It has no padding mask, so it is scored one file at a time."""
    import sys

    sys.path.insert(0, repo)  # before the first `src` import, so the main repo's package wins
    from src.models.components.xlsr_conformertcm_baseline import Model as TCM

    conf = {"emb_size": 144, "heads": 4, "kernel_size": 31, "n_encoders": 4, "type": "conv", "pooling": "first"}
    m = TCM(conf, ssl)
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=True)
    m.eval().to(device)
    return lambda x, lens: m(x)


def load_model(ckpt: str, device: str):
    """Lightning checkpoint, or a slim bundle {"net": state_dict, "args": {...}} (no hydra pickles,
    so it loads on hosts with a different hydra version)."""
    from transformers import Wav2Vec2Config

    from src.models.components.xlsr_hf_conformertcm import Model

    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    if "net" in c:
        args, sd = c["args"], c["net"]
    else:
        args = c["hyper_parameters"]["args"]
        sd = {k[len("net."):]: v for k, v in c["state_dict"].items() if k.startswith("net.")}
    front = dict(args["frontend"])
    cfg = Wav2Vec2Config.from_pretrained(front.pop("pretrained"))
    m = Model(conformer=dict(args["conformer"]), frontend=dict(front, pretrained=None, config=cfg))
    m.load_state_dict(sd, strict=True)
    return m.eval().to(device)


class Files(torch.utils.data.Dataset):
    def __init__(self, rows, sim8k, crop=0):
        self.rows, self.sim8k, self.crop = rows, sim8k, crop

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        key, path = self.rows[i]
        try:
            a, sr = sf.read(path, dtype="float32", always_2d=True)
            a = a.mean(1)
            if sr != SR:
                a = soxr.resample(a, sr, SR)
            if self.crop:  # fixed-length view from the start, repeat-padded (the MDT short-duration matrix)
                a = np.tile(a, -(-self.crop // len(a)))[: self.crop]
            a = np.ascontiguousarray(a[:MAXLEN], dtype=np.float32)
            a8 = soxr.resample(soxr.resample(a, SR, 8000), 8000, SR).astype(np.float32) if self.sim8k else None
            return key, a, a8
        except Exception as e:  # unreadable file: reported, left unscored
            print("LOAD FAIL", path, repr(e)[:160], flush=True)
            return key, None, None


def pad_batch(wavs, device):
    lens = [max(len(w), MINLEN) for w in wavs]
    x = torch.zeros(len(wavs), max(lens))
    for j, w in enumerate(wavs):
        x[j, : len(w)] = torch.as_tensor(w)  # the DataLoader already converts arrays to tensors
    return x.to(device, non_blocking=True), torch.tensor(lens, device=device)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--sim8k", action="store_true")
    ap.add_argument("--budget-sec", type=float, default=480.0, help="padded audio seconds per batch")
    ap.add_argument("--max-batch", type=int, default=128)
    ap.add_argument("--buffer", type=int, default=1024, help="files sorted by length together")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--crop-sec", type=float, default=0.0, help="score a fixed-length view from the start instead")
    ap.add_argument("--arch", choices=["hf_tcm", "tcm_mdt"], default="hf_tcm")
    ap.add_argument("--repo", default=os.path.expanduser("~/code/Lightning-hydra-ADD"), help="tcm_mdt: main repo checkout")
    ap.add_argument("--ssl", default=None, help="tcm_mdt: fairseq xlsr2_300m.pt (default <repo>/pretrained/xlsr2_300m.pt)")
    a = ap.parse_args()

    rows = [ln.rstrip("\n").split("\t") for ln in open(a.list) if ln.strip()]
    rows = rows[a.shard :: a.num_shards]
    done = set()
    if os.path.exists(a.out):
        done = {ln.split("\t", 1)[0] for ln in open(a.out)}
    rows = [r for r in rows if r[0] not in done]
    print(f"to score {len(rows)} (already {len(done)})", flush=True)
    if not rows:
        return

    if a.arch == "tcm_mdt":
        a.max_batch = 1
        model = load_tcm_mdt(a.ckpt, a.repo, a.ssl or os.path.join(a.repo, "pretrained/xlsr2_300m.pt"), a.device)
    else:
        model = load_model(a.ckpt, a.device)
    dl = torch.utils.data.DataLoader(Files(rows, a.sim8k, int(a.crop_sec * SR)), batch_size=None, num_workers=a.workers,
                                     prefetch_factor=16, persistent_workers=False)
    budget = int(a.budget_sec * SR)
    out = open(a.out, "a")
    n_done, t0, buf = 0, time.time(), []

    @torch.inference_mode()
    def logits(wavs):
        x, lens = pad_batch(wavs, a.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(x, lens).float().cpu().numpy()

    def flush():
        nonlocal n_done
        good = [b for b in buf if b[1] is not None]
        good.sort(key=lambda b: len(b[1]))
        i = 0
        while i < len(good):
            j = i + 1  # grow while the padded size (longest = last, sorted) fits the budget
            while j < len(good) and j - i < a.max_batch and len(good[j][1]) * (j + 1 - i) <= budget:
                j += 1
            chunk = good[i:j]
            l16 = logits([b[1] for b in chunk])
            l8 = logits([b[2] for b in chunk]) if a.sim8k else None
            for k, b in enumerate(chunk):
                cols = [b[0], f"{l16[k, 0]:.5f}", f"{l16[k, 1]:.5f}"]
                if a.sim8k:
                    cols += [f"{l8[k, 0]:.5f}", f"{l8[k, 1]:.5f}"]
                out.write("\t".join(cols) + "\n")
            i = j
        n_done += len(buf)
        out.flush()
        buf.clear()
        print(f"{n_done}/{len(rows)} {n_done / (time.time() - t0):.1f} files/s", flush=True)

    for key, w, w8 in dl:
        # copy out of the worker's shared-memory tensor: each live tensor holds a file descriptor,
        # and a 1024-file buffer of them exceeds the default `ulimit -n` of 1024
        buf.append((key, None if w is None else w.numpy().copy(), None if w8 is None else w8.numpy().copy()))
        if len(buf) >= a.buffer:
            flush()
    if buf:
        flush()
    out.close()
    print(f"done {len(rows)} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
