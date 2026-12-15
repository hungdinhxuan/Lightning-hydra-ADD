"""GPU-only throughput of HF XLS-R + masked Conformer-TCM on synthetic bucketed batches.

No data loading: every step is a random padded batch shaped exactly like
BucketDataModule output for one bucket (B = max_batch_seconds // bucket, lengths
uniform inside the bucket). Reports ms/step, padded audio seconds per second and
peak memory per bucket, so the max batch for a GPU and the effect of
torch.compile / gradient checkpointing / TF32 can be read off directly.

  python scripts/dec2026/bench_bucket_gpu.py --max-batch-seconds 160 200 240
  python scripts/dec2026/bench_bucket_gpu.py --max-batch-seconds 320 --grad-ckpt
"""

import argparse
import time

import rootutils
import torch

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.models.components.xlsr_hf_conformertcm import Model  # noqa: E402

SR = 16000
CONFORMER = dict(emb_size=144, heads=4, kernel_size=31, n_encoders=4, pooling="first")


def make_batch(bucket_s: float, lower_s: float, mbs: float, device) -> tuple:
    b = max(2, int(mbs // bucket_s) // 2 * 2)
    hi = int(bucket_s * SR)
    lo = int(lower_s * SR) + 1
    lengths = torch.randint(lo, hi + 1, (b,), device=device)
    wav = torch.randn(b, hi, device=device) * 0.1
    wav = wav * (torch.arange(hi, device=device)[None] < lengths[:, None])
    labels = torch.randint(0, 2, (b,), device=device)
    return wav, lengths, labels


def run(args, mbs: float) -> None:
    torch.manual_seed(0)
    dev = torch.device("cuda")
    model = Model(CONFORMER, frontend={"pretrained": args.pretrained, "attn_implementation": args.attn}).to(dev)
    model.train()
    if args.grad_ckpt:
        model.front_end.model.gradient_checkpointing_enable()
    fwd = torch.compile(model, dynamic=True) if args.compile else model
    front = [p for n, p in model.named_parameters() if "front_end." in n]
    rest = [p for n, p in model.named_parameters() if "front_end." not in n]
    if args.muon:
        from src.models.components.muon import MuonAdamW

        groups = {}
        for n, p in model.named_parameters():
            groups.setdefault(("front_end." in n, p.ndim == 2 and not n.startswith("backend.fc5.")), []).append(p)
        opt = MuonAdamW([{"params": ps, "use_muon": m, "lr": 1e-5 if f else 5e-5} for (f, m), ps in groups.items()])
    else:
        opt = torch.optim.AdamW([{"params": front, "lr": 1e-5}, {"params": rest, "lr": 5e-5}], fused=True)
    crit = torch.nn.CrossEntropyLoss()

    bounds = args.buckets
    print(f"\n== max_batch_seconds={mbs}  compile={args.compile} grad_ckpt={args.grad_ckpt} "
          f"attn={args.attn} tf32={args.tf32} muon={args.muon}")
    print(f"{'bucket':>7} {'B':>4} {'ms/step':>8} {'pad_s/s':>8} {'peak_GB':>8}")
    tot_s, tot_t = 0.0, 0.0
    for i, b in enumerate(bounds):
        lower = bounds[i - 1] if i else 0.0
        try:
            for step in range(args.warmup + args.steps):
                if step == args.warmup:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    t0 = time.perf_counter()
                wav, lengths, labels = make_batch(b, lower, mbs, dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = crit(fwd(wav, lengths).float(), labels)
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / args.steps
            bsz = wav.shape[0]
            peak = torch.cuda.max_memory_allocated() / 2**30
            print(f"{b:7.0f} {bsz:4d} {dt * 1e3:8.0f} {bsz * b / dt:8.0f} {peak:8.1f}", flush=True)
            tot_s += bsz * b
            tot_t += dt
        except torch.OutOfMemoryError:
            print(f"{b:7.0f}  OOM", flush=True)
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
    if tot_t:
        print(f"  uniform-bucket mean: {tot_s / tot_t:.0f} padded s/s")
    del model, fwd, opt
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-batch-seconds", type=float, nargs="+", default=[200.0])
    ap.add_argument("--buckets", type=float, nargs="+", default=[2, 4, 6, 8, 12, 16])
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--muon", action="store_true")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--pretrained", default="facebook/wav2vec2-xls-r-300m")
    args = ap.parse_args()
    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(torch.cuda.get_device_name(0), torch.__version__)
    for mbs in args.max_batch_seconds:
        run(args, mbs)


if __name__ == "__main__":
    main()
