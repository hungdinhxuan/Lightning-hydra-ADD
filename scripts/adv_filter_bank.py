#!/usr/bin/env python3
"""Build a bank of white-box adversarial filters (Malafide / Malacopula style) against a CM.

ASVspoof5's AT attacks (A18, A20, A23, A27, A30-A32) pass a spoof through a filter optimised to
make a CM call it bona fide: Malafide is a linear FIR, Malacopula a Hammerstein model
(sum_k h_k * x^k). Random filters of the same shape barely move our model, so the damage comes
from the optimisation; this script reproduces it against our own model, one "universal" filter
per (attack, kind, length, seed), fitted on some utterances of the attack and checked on others.

Per filter, the report gives the held-out spoof accuracy and median (bona - spoof) logit without
and with the filter, plus the same on bona fide (a good filter for training must hit spoof hard).

python scripts/adv_filter_bank.py --model pretrained/May_21_2026_TCM_MDT.pt \
    --protocol /data/hungdx/asv5_cl/protocols/novel_protocol_2c.txt --data_dir /data/hungdx/asv5_cl/root \
    --attacks A01 A12 --kinds malafide malacopula --lengths 257 --seeds 0 --out bank.pt
"""
import argparse
import collections
import os
import random

import numpy as np
import rootutils
import soundfile as sf
import torch
import torch.nn.functional as F

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.models.components.xlsr_conformertcm_baseline import Model  # noqa: E402

CONFORMER = dict(emb_size=144, heads=4, kernel_size=31, n_encoders=4, type="conv", pooling="first")
ASV5_TSV = ("ASVspoof5.train.tsv", "ASVspoof5.dev.track_1.tsv")
ORDERS = 3  # Malacopula: x, x^2, x^3


def load_model(path, ssl, device):
    net = Model(CONFORMER, ssl)
    sd = torch.load(path, map_location="cpu", weights_only=False)
    net.load_state_dict({k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in sd.items()}, strict=True)
    net.eval().to(device)
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def utts_by_attack(protocol, asv5_dir):
    attack = {}
    for t in ASV5_TSV:
        for line in open(os.path.join(asv5_dir, t)):
            p = line.split()
            attack[p[1]] = p[7]
    by = collections.defaultdict(list)
    for line in open(protocol):
        path, subset, key = line.split()
        if subset != "train":
            continue
        a = attack.get(os.path.basename(path)[:-4], "-") if key == "spoof" else "bonafide"
        by[a].append(path)
    return by


def crop(x, n, rng):
    if len(x) < n:
        x = np.tile(x, n // len(x) + 1)
    s = rng.randint(0, len(x) - n)
    return x[s:s + n]


def load_batch(paths, data_dir, n, rng):
    return torch.from_numpy(np.stack([crop(sf.read(os.path.join(data_dir, p), dtype="float32")[0], n, rng)
                                      for p in paths]))


class AdvFilter(torch.nn.Module):
    """Malafide: one FIR (orders=1). Malacopula: one FIR per power of x (orders=3).
    Starts as the identity; the output keeps the input's RMS, so only the colouring is learnt."""

    def __init__(self, length, orders):
        super().__init__()
        h = torch.zeros(orders, length)
        h[0, length // 2] = 1.0
        self.h = torch.nn.Parameter(h)

    def forward(self, x):  # x: (B, T)
        y = 0
        for k in range(self.h.shape[0]):
            xk = x ** (k + 1)
            y = y + F.conv1d(xk[:, None], self.h[k].flip(0)[None, None], padding=self.h.shape[1] // 2)[:, 0]
        return y * (x.pow(2).mean(1, keepdim=True) / (y.pow(2).mean(1, keepdim=True) + 1e-8)).sqrt()


@torch.no_grad()
def score(net, x, filt=None, bs=16):
    out = []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs]
        if filt is not None:
            xb = filt(xb)
        o = net(xb).float()
        out.append(o[:, 1] - o[:, 0])
    return torch.cat(out).cpu().numpy()


def fit(net, train_x, length, orders, steps, lr, bs, device, rng, amp=True):
    filt = AdvFilter(length, orders).to(device)
    opt = torch.optim.Adam(filt.parameters(), lr=lr)
    target = torch.ones(bs, dtype=torch.long, device=device)  # bona fide
    for _ in range(steps):
        idx = rng.sample(range(len(train_x)), min(bs, len(train_x)))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss = F.cross_entropy(net(filt(train_x[idx])).float(), target[:len(idx)])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return filt.eval(), loss.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ssl", default="pretrained/xlsr2_300m.pt")
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--asv5_dir", default="/data/Datasets/ASVspoof5")
    ap.add_argument("--attacks", nargs="+", required=True)
    ap.add_argument("--kinds", nargs="+", default=["malafide", "malacopula"])
    ap.add_argument("--lengths", nargs="+", type=int, default=[257])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--n_fit", type=int, default=64)
    ap.add_argument("--n_check", type=int, default=128)
    ap.add_argument("--crop", type=int, default=64000)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fp32", action="store_true", help="no bf16 autocast while fitting")
    a = ap.parse_args()

    net = load_model(a.model, a.ssl, a.device)
    by = utts_by_attack(a.protocol, a.asv5_dir)
    rng0 = random.Random(0)
    bona = load_batch(rng0.sample(by["bonafide"], a.n_check), a.data_dir, a.crop, rng0).to(a.device)
    bona_clean = score(net, bona)
    bank, rows = [], []
    for attack in a.attacks:
        for seed in a.seeds:
            rng = random.Random(f"{attack}-{seed}")
            paths = rng.sample(by[attack], a.n_fit + a.n_check)
            fit_x = load_batch(paths[:a.n_fit], a.data_dir, a.crop, rng).to(a.device)
            chk_x = load_batch(paths[a.n_fit:], a.data_dir, a.crop, rng).to(a.device)
            clean = score(net, chk_x)
            for kind in a.kinds:
                for length in a.lengths:
                    torch.manual_seed(seed)
                    filt, loss = fit(net, fit_x, length, 1 if kind == "malafide" else ORDERS,
                                     a.steps, a.lr, a.bs, a.device, rng, amp=not a.fp32)
                    adv, bona_adv = score(net, chk_x, filt), score(net, bona, filt)
                    r = dict(attack=attack, kind=kind, length=length, seed=seed, loss=loss,
                             spoof_acc_clean=100 * (clean < 0).mean(), spoof_acc_adv=100 * (adv < 0).mean(),
                             spoof_med_clean=float(np.median(clean)), spoof_med_adv=float(np.median(adv)),
                             bona_acc_clean=100 * (bona_clean >= 0).mean(), bona_acc_adv=100 * (bona_adv >= 0).mean())
                    rows.append(r)
                    bank.append(dict(r, h=filt.h.detach().cpu()))
                    print(" ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()),
                          flush=True)
                    torch.save(bank, a.out)
    print(f"wrote {len(bank)} filters to {a.out}")


if __name__ == "__main__":
    main()
