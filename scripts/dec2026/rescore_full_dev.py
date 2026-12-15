#!/usr/bin/env python3
"""Re-score saved weight checkpoints on the full dev set with the current validation metrics.

Used when the selection metric changes mid-run (2026-12-03: ``macro_eer_bal`` was added at
step 60k, so ``best_step_020000/040000/060000`` were never scored with it). Runs the same
validation path as training (eager net, all-rank gather, ``summarize_validation``) under the
same experiment config, and writes one JSON line per checkpoint.

  .venv-dec2026/bin/python scripts/dec2026/rescore_full_dev.py \
      --experiment dec2026/v6_hf_xlsr_tcm_bucket --out <run_dir>/rescore_full_dev.jsonl \
      <run_dir>/checkpoints/best_step_020000.ckpt ...

Development data only: never point it at evaluation shards.
"""

import argparse
import json
import os

import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

import hydra  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from lightning import Trainer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--overrides", nargs="*", default=[])
    args = ap.parse_args()

    config_dir = os.path.join(os.environ["PROJECT_ROOT"], "configs")
    with initialize_config_dir(config_dir=config_dir, version_base="1.3"):
        cfg = compose("train.yaml", overrides=[f"experiment={args.experiment}", *args.overrides])
    assert "evaluation" not in cfg.data.val_shards, "development data only"

    datamodule = hydra.utils.instantiate(cfg.data)
    datamodule.val_mode = "full"
    model = hydra.utils.instantiate(cfg.model)
    model.val_kind = "rescore"  # logged as val_rescore/*
    trainer = Trainer(accelerator="gpu", devices=cfg.trainer.devices, strategy=hydra.utils.instantiate(cfg.trainer.strategy),
                      precision=cfg.trainer.precision, logger=False, enable_checkpointing=False,
                      enable_progress_bar=False, num_sanity_val_steps=0, limit_val_batches=1.0,
                      use_distributed_sampler=False)
    for ckpt in args.ckpts:
        # our own checkpoints (they hold hparams objects, so not loadable with weights_only=True)
        trainer.validate(model=model, datamodule=datamodule, ckpt_path=ckpt, verbose=False, weights_only=False)
        if trainer.is_global_zero:
            row = {"ckpt": ckpt, **{k[len("val_rescore/"):]: float(v) for k, v in trainer.callback_metrics.items()
                                    if k.startswith("val_rescore/")}}
            with open(args.out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{os.path.basename(ckpt)}: macro_eer={row['macro_eer']:.4f} macro_eer_bal={row['macro_eer_bal']:.4f} "
                  f"pooled_eer={row['pooled_eer']:.4f} n={int(row['n_samples'])}", flush=True)


if __name__ == "__main__":
    main()
