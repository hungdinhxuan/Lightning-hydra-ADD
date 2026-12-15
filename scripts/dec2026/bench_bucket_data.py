"""Data-only throughput of BucketDataModule's train stream (no model).

Reports per loader: batches/s, padded and real audio seconds/s, padding ratio.
One loader = one DDP rank; compare its padded s/s with the GPU's padded s/s
(bench_bucket_gpu.py) to see whether a rank would wait on data.

  DSD_REGISTRY_ROOT=/data/hungdx/registry_shards \
  python scripts/dec2026/bench_bucket_data.py --workers 4 8 12 --max-batch-seconds 240
"""

import argparse
import os
import time

import rootutils
import torch

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.bucket_datamodule import BucketDataModule  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("DSD_REGISTRY_ROOT", "/data/hungdx/registry_shards"))
    ap.add_argument("--version", default="v5.0.0")
    ap.add_argument("--workers", type=int, nargs="+", default=[8])
    ap.add_argument("--prefetch", type=int, default=4)
    ap.add_argument("--max-batch-seconds", type=float, default=240.0)
    ap.add_argument("--batches", type=int, default=150)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--buckets", type=float, nargs="+", default=[2, 4, 6, 8, 12, 16])
    ap.add_argument("--interleave", type=int, default=1)
    ap.add_argument("--aug-from", default=None,
                    help="experiment name whose data.augmentation_methods/args to apply, e.g. dec2026/v6_hf_xlsr_tcm_bucket")
    ap.add_argument("--methods", nargs="+", default=None, help="override the experiment's augmentation_methods")
    args = ap.parse_args()
    rel = f"{args.root}/data/development/releases/{args.version}"
    torch.set_num_threads(1)
    aug = {}
    if args.aug_from:
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf

        with initialize_config_dir(config_dir=os.path.join(os.environ["PROJECT_ROOT"], "configs"), version_base="1.3"):
            data = compose("train.yaml", overrides=[f"experiment={args.aug_from}"]).data
        aug = dict(augmentation_methods=list(args.methods or data.augmentation_methods),
                   augmentation_args=OmegaConf.to_container(data.augmentation_args, resolve=True))
        print("augmentation:", aug["augmentation_methods"], flush=True)
    for w in args.workers:
        dm = BucketDataModule(
            train_shards=f"{rel}/train_shards.txt", val_shards=f"{rel}/dev_shards.txt", shard_root=args.root,
            max_batch_seconds=args.max_batch_seconds, num_workers=w, prefetch_factor=args.prefetch,
            train_epoch_batches=10**9, bucket_boundaries_sec=args.buckets, shard_interleave=args.interleave, **aug,
        )
        it = iter(dm.train_dataloader())
        for _ in range(args.warmup):
            next(it)
        pad = real = n = 0
        t0 = time.perf_counter()
        for _ in range(args.batches):
            wav, lengths = next(it)[:2]
            pad += wav.numel() / 16000
            real += lengths.sum().item() / 16000
            n += wav.shape[0]
        dt = time.perf_counter() - t0
        print(f"workers={w:3d} prefetch={args.prefetch}  {args.batches / dt:6.2f} batch/s  "
              f"padded {pad / dt:7.0f} s/s  real {real / dt:7.0f} s/s  pad {1 - real / pad:5.1%}  "
              f"mean B {n / args.batches:5.1f}  buckets={len(args.buckets)}", flush=True)
        del it, dm


if __name__ == "__main__":
    main()
