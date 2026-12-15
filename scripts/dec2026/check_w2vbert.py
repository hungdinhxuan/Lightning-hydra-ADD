#!/usr/bin/env python3
"""Step-0 checks for the w2v-BERT 2.0 + MHASP model (src/models/components/w2vbert_mhasp.py).

  1. KaldiFbank vs HF SeamlessM4TFeatureExtractor: single files and a padded batch (features + mask).
  2. Padding invariance of the full model (fp32): each clip alone vs inside a zero-padded batch.
  3. Train-step throughput / peak memory (bf16 autocast, fwd+bwd+AdamW) per (budget, crop length).

  python scripts/dec2026/check_w2vbert.py --audio_dir /data/hungdx/v8/data/asv19_la_train --device cuda:0
  python scripts/dec2026/check_w2vbert.py --audio_dir ... --skip_checks --grad_ckpt --bench_budget 240 480
"""
import argparse, glob, os, random, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import rootutils  # noqa: E402

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
from transformers import SeamlessM4TFeatureExtractor  # noqa: E402

from src.models.components.w2vbert_mhasp import KaldiFbank, Model  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--audio_dir", required=True)
p.add_argument("--device", default="cuda:0")
p.add_argument("--n", type=int, default=24)
p.add_argument("--bench_seconds", type=float, nargs="+", default=[4, 8, 12])
p.add_argument("--bench_budget", type=float, nargs="+", default=[120.0, 240.0], help="audio seconds per batch")
p.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing in the encoder")
p.add_argument("--skip_checks", action="store_true", help="benchmark only")
a = p.parse_args()
random.seed(0); torch.manual_seed(0)
dev = torch.device(a.device)


def pad(ws):
    b = torch.zeros(len(ws), max(map(len, ws)))
    for i, w in enumerate(ws):
        b[i, : len(w)] = torch.from_numpy(w)
    return b, torch.tensor([len(w) for w in ws])


def checks():
    files = random.sample(sorted(glob.glob(f"{a.audio_dir}/*.flac") + glob.glob(f"{a.audio_dir}/*.wav")), a.n)
    wavs = [sf.read(f, dtype="float32")[0] for f in files]
    wavs += [wavs[0][:16000 + 123], wavs[1][:401 * 160 + 7], wavs[2][:3200]]  # odd frame counts, short clip
    print(f"clips {len(wavs)}, lengths {min(map(len, wavs))}..{max(map(len, wavs))} samples")

    hf = SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
    fb = KaldiFbank()
    diffs = []
    for w in wavs:
        ref = hf(w, sampling_rate=16000, return_tensors="np")
        out, mask = fb(torch.from_numpy(w)[None])
        assert out.shape[1] == ref["input_features"].shape[1], (out.shape, ref["input_features"].shape)
        v = ref["attention_mask"][0].astype(bool)
        assert (mask[0].numpy() == v).all()
        diffs.append(np.abs(out[0].numpy() - ref["input_features"][0])[v].ravel())
    d = np.concatenate(diffs)
    print(f"[1a] single-clip features |diff|: max {d.max():.2e}, p99.9 {np.quantile(d, 0.999):.2e}, mean {d.mean():.2e}")
    ref = hf(wavs, sampling_rate=16000, padding=True, return_tensors="np")
    out, mask = fb(*pad(wavs))
    v = ref["attention_mask"].astype(bool)
    print(f"[1b] padded batch: frames ours {out.shape[1]} vs hf {v.shape[1]}, mask equal {(mask.numpy() == v).all()}, "
          f"valid max|diff| {np.abs(out.numpy() - ref['input_features'])[v].max():.2e}")

    model = Model(head={}, frontend={"pretrained": "facebook/w2v-bert-2.0", "layer_mix": True}).to(dev).eval()
    print(f"[2] params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M "
          f"(encoder {sum(p.numel() for p in model.encoder.parameters()) / 1e6:.1f}M)")
    sub = wavs[:8] + wavs[-3:]
    with torch.no_grad():
        b, lb = pad(sub)
        batched = model(b.to(dev), lb.to(dev)).cpu()
        alone = torch.cat([model(torch.from_numpy(w)[None].to(dev)).cpu() for w in sub])
    print(f"[2] padded vs alone logits max|diff| = {(batched - alone).abs().max():.2e} (fp32)")
    del model; torch.cuda.empty_cache()


def bench():
    model = Model(head={}, frontend={"pretrained": "facebook/w2v-bert-2.0", "layer_mix": True}).to(dev)
    if a.grad_ckpt:
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    for budget in a.bench_budget:
        for sec in a.bench_seconds:
            bs = max(1, int(budget // sec))
            x = torch.randn(bs, int(sec * 16000), device=dev) * 0.05
            y = torch.randint(0, 2, (bs,), device=dev)
            opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
            try:
                times = []
                for _ in range(6):
                    torch.cuda.synchronize(dev); t = time.time()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = torch.nn.functional.cross_entropy(model(x).float(), y)
                    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
                    torch.cuda.synchronize(dev); times.append(time.time() - t)
                ms = 1000 * np.median(times[2:])
                print(f"[3] ckpt={a.grad_ckpt} crop {sec:>4.0f}s x {bs:>3d} = {bs * sec:4.0f} audio-s: {ms:7.0f} ms/step, "
                      f"{bs * sec / (ms / 1000):6.0f} audio-s/s, peak {torch.cuda.max_memory_allocated(dev) / 2**30:5.1f} GiB, "
                      f"finite {bool(torch.isfinite(loss))}", flush=True)
            except torch.OutOfMemoryError:
                print(f"[3] ckpt={a.grad_ckpt} crop {sec:>4.0f}s x {bs:>3d} = {bs * sec:4.0f} audio-s: OOM", flush=True)
                opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()


if not a.skip_checks:
    checks()
bench()
