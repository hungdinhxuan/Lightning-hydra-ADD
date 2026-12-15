"""End-to-end training lifecycle on CPU with a tiny model: validation cadence, checkpointing,
crash + resume, early stopping, telemetry, checkpoint averaging."""

from functools import partial

import pandas as pd
import pytest
import torch
from lightning import LightningDataModule, LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from omegaconf import OmegaConf
from transformers import get_cosine_schedule_with_warmup

from src.callbacks.dec2026 import (FullValidationCheckpoint, FullValidationEarlyStopping, RecoveryCheckpoint,
                                   TrainingTelemetry, ValidationSchedule)
from src.data.bucket_datamodule import BucketDataModule
from src.models.xlsr_hf_conformertcm_module import XLSRHFConformerTCMLitModule
from src.utils.utils import average_checkpoints
from test_bucket_datamodule import _write_corpus_shards
from test_xlsr_hf_conformertcm import CONFORMER, tiny_w2v_config

SR = 16000


@pytest.fixture(scope="module")
def shards(tmp_path_factory):
    root = tmp_path_factory.mktemp("shards")
    train = (_write_corpus_shards(root, "bonaA", "bona", 2, 12, seconds=1.0, sr=SR)
             + _write_corpus_shards(root, "spoofA", "spoof", 2, 12, seconds=1.0, sr=SR))
    dev = (_write_corpus_shards(root, "devbona", "bona", 2, 6, seconds=1.2, sr=SR)
           + _write_corpus_shards(root, "devspoof", "spoof", 2, 6, seconds=1.2, sr=SR))
    (root / "train.txt").write_text("\n".join(train) + "\n")
    (root / "dev.txt").write_text("\n".join(dev) + "\n")
    (root / "fast.txt").write_text(f"{dev[0]}\n{dev[2]}\n")
    return root


def make_dm(root, epoch_batches=10):
    return BucketDataModule(train_shards=str(root / "train.txt"), val_shards=str(root / "dev.txt"),
                            fast_val_shards=str(root / "fast.txt"), shard_root=str(root), sample_rate=SR,
                            bucket_boundaries_sec=[1.0, 1.5], max_batch_seconds=4.0, queue_cap=8,
                            sample_shuffle=0, train_epoch_batches=epoch_batches, num_workers=0, shard_interleave=2)


def make_module(max_steps):
    return XLSRHFConformerTCMLitModule(
        optimizer=partial(torch.optim.AdamW, lr=1e-3),
        scheduler=partial(get_cosine_schedule_with_warmup, num_warmup_steps=2, num_training_steps=max_steps),
        args={"conformer": CONFORMER, "frontend": {"config": tiny_w2v_config()}},
        eer_min_cell=1,
    )


class Crash(RuntimeError):
    pass


class CrashAt(ModelCheckpoint.__mro__[-2]):  # lightning Callback
    def __init__(self, step):
        self.step = step

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step == self.step:
            raise Crash(f"simulated failure at step {self.step}")


def make_trainer(out, max_steps, extra=(), patience=10, min_steps=0, version=0, clip=0.0, min_delta=0.0):
    callbacks = [
        ValidationSchedule(fast_every=5, full_every=10),
        FullValidationCheckpoint(dirpath=out / "ckpt", filename="best_step_{step:06d}", monitor="val/macro_eer",
                                 mode="min", save_top_k=3, save_weights_only=True, auto_insert_metric_name=False,
                                 save_on_train_epoch_end=False),
        RecoveryCheckpoint(dirpath=out / "ckpt", filename="recovery_step_{step:06d}", every_n_train_steps=5,
                        monitor="step", mode="max", save_top_k=2, save_last="link", auto_insert_metric_name=False,
                        save_on_train_epoch_end=False),
        FullValidationEarlyStopping(monitor="val/macro_eer", mode="min", patience=patience, min_steps=min_steps,
                                    min_delta=min_delta, check_on_train_epoch_end=False),
        TrainingTelemetry(sample_rate=SR, mix_every=10),
        *extra,
    ]
    return Trainer(accelerator="cpu", devices=1, max_steps=max_steps, max_epochs=-1, val_check_interval=5,
                   check_val_every_n_epoch=None, log_every_n_steps=5, num_sanity_val_steps=1,
                   gradient_clip_val=clip or None,
                   logger=CSVLogger(str(out), name="logs", version=version), callbacks=callbacks,
                   enable_progress_bar=False, enable_model_summary=False, default_root_dir=str(out))


def _metrics(out, version=0):
    return pd.read_csv(out / "logs" / f"version_{version}" / "metrics.csv")


def _steps_with(df, column):
    return sorted(df.loc[df[column].notna(), "step"].astype(int).unique()) if column in df else []


def test_lifecycle_cadence_crash_resume_and_averaging(shards, tmp_path):
    torch.manual_seed(0)
    # run 1 crashes right after the step-17 batch (recovery checkpoint exists for step 15)
    trainer = make_trainer(tmp_path, max_steps=30, extra=[CrashAt(17)])
    with pytest.raises(Crash):
        trainer.fit(make_module(30), datamodule=make_dm(shards))
    assert (tmp_path / "ckpt" / "last.ckpt").exists()
    state = torch.load(tmp_path / "ckpt" / "last.ckpt", weights_only=False)
    assert state["global_step"] == 15
    assert state["optimizer_states"][0]["state"], "recovery checkpoint must carry optimizer state"

    # run 2 resumes from last.ckpt and finishes
    module = make_module(30)
    trainer = make_trainer(tmp_path, max_steps=30, version=1)
    # own checkpoint with partial() hparams; src/train.py forces weights_only=False globally
    trainer.fit(module, datamodule=make_dm(shards), ckpt_path=str(tmp_path / "ckpt" / "last.ckpt"), weights_only=False)
    assert trainer.global_step == 30
    assert trainer.lr_scheduler_configs[0].scheduler.last_epoch == 30  # schedule continued, not restarted

    df = pd.concat([_metrics(tmp_path, 0), _metrics(tmp_path, 1)])
    full, fast = _steps_with(df, "val/macro_eer"), _steps_with(df, "val_fast/macro_eer")
    # Lightning logs the validation of step s under step s-1 (global_step before the increment).
    # Run 1 validated 5 (fast), 10 (full), 15 (fast); run 2 must not repeat 15.
    assert [s + 1 for s in full] == [10, 20, 30]
    assert [s + 1 for s in fast] == [5, 15, 25]
    assert _steps_with(df, "val/n_duplicate_keys") and df["val/n_duplicate_keys"].dropna().eq(0).all()
    assert df["val/n_samples"].dropna().eq(24).all() and df["val_fast/n_samples"].dropna().eq(12).all()
    for key in ("perf/audio_s_per_s", "perf/data_wait_ms", "perf/padding_ratio", "train/grad_norm",
                "sampling/bucketer_dropped_frac", "sampling/bucketer_cropped_frac",
                "sampling/bona_frac", "sampling/corpus/bonaA"):
        assert key in df and df[key].notna().any(), key
    assert (tmp_path / "logs" / "version_1" / "sampling_counts.json").exists()

    # best checkpoints come only from full validations (steps 10/20/30), recovery keeps the 2 newest
    best = trainer.checkpoint_callback.best_k_models
    assert {int(p.split("best_step_")[1][:6]) for p in best} <= {10, 20, 30}
    recovery = sorted(p.name for p in (tmp_path / "ckpt").glob("recovery_step_*.ckpt"))
    assert recovery == ["recovery_step_000025.ckpt", "recovery_step_000030.ckpt"]

    files = [p for p, _ in sorted(best.items(), key=lambda kv: float(kv[1]))]
    averaged = average_checkpoints(str(tmp_path / "ckpt"), module, top_k=3, checkpoint_files=files)
    sd = torch.load(averaged, weights_only=False)["state_dict"]
    ref = [torch.load(f, weights_only=False)["state_dict"] for f in files]
    name = "net.backend.fc5.weight"
    torch.testing.assert_close(sd[name], sum(r[name] for r in ref) / len(ref))
    make_module(30).load_state_dict(sd)  # loads strictly


def test_early_stopping_waits_for_min_steps_and_counts_only_full_validations(shards, tmp_path):
    torch.manual_seed(0)
    module = make_module(60)
    module.configure_optimizers = lambda: torch.optim.SGD(module.parameters(), lr=0.0)  # metric never improves
    trainer = make_trainer(tmp_path, max_steps=60, patience=1, min_steps=40)
    trainer.fit(module, datamodule=make_dm(shards))
    es = next(c for c in trainer.callbacks if isinstance(c, FullValidationEarlyStopping))
    # patience 1 is exhausted at the step-20 full check, but the stop is held until step 40
    assert trainer.global_step == 40
    assert es.wait_count >= 1


def test_schedule_rejects_inconsistent_trainer(shards, tmp_path):
    trainer = Trainer(accelerator="cpu", max_steps=12, val_check_interval=5, check_val_every_n_epoch=None,
                      callbacks=[ValidationSchedule(5, 10)], logger=False, enable_progress_bar=False)
    with pytest.raises(ValueError, match="not a multiple of fast_every"):
        trainer.fit(make_module(12), datamodule=make_dm(shards))
    with pytest.raises(ValueError, match="multiple of fast_every"):
        ValidationSchedule(fast_every=5000, full_every=12000)


def test_run_manifest_records_code_data_env_and_seed(tmp_path):
    import json
    import os

    from src.utils.run_manifest import write_run_manifest

    cfg = OmegaConf.create({"seed": 7, "data": {"_target_": "x", "train_shards": "/r/releases/v6.0.0/train_shards.txt"}})
    path = write_run_manifest(cfg, str(tmp_path), os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    manifest = json.loads(open(path).read())
    assert manifest["seeds"]["seed"] == 7
    assert manifest["dataset"]["dataset_versions"] == ["v6.0.0"]
    assert manifest["git"]["commit"] and "packages" in manifest["environment"]
    assert manifest["config"]["seed"] == 7


def test_recovery_checkpoint_after_full_validation_carries_its_callback_state(shards, tmp_path):
    """Step 10 is a recovery step and a full-validation step. The step-10 recovery checkpoint
    must be written after that validation, or resuming from it silently drops the step-10
    result from best-checkpoint and early-stopping state (and the validation is not re-run).
    Production has no epoch boundaries (one virtual epoch of 1e9 batches), so neither here:
    an epoch ending on the checkpoint step hides the ordering."""
    torch.manual_seed(0)
    trainer = make_trainer(tmp_path, max_steps=30, extra=[CrashAt(11)], min_delta=0.0005)
    with pytest.raises(Crash):
        trainer.fit(make_module(30), datamodule=make_dm(shards, epoch_batches=10**6))
    state = torch.load(tmp_path / "ckpt" / "last.ckpt", weights_only=False)
    assert state["global_step"] == 10
    by_type = {k.split("{")[0]: v for k, v in state["callbacks"].items()}
    best = by_type["FullValidationCheckpoint"]
    assert [p.rsplit("/", 1)[1] for p in best["best_k_models"]] == ["best_step_000010.ckpt"]
    stop = by_type["FullValidationEarlyStopping"]
    assert torch.isfinite(stop["best_score"]) and stop["wait_count"] == 0
    assert float(stop["best_score"]) == pytest.approx(float(best["best_model_score"]))

    module = make_module(30)
    trainer = make_trainer(tmp_path, max_steps=30, version=1, min_delta=0.0005)
    trainer.fit(module, datamodule=make_dm(shards, epoch_batches=10**6), ckpt_path=str(tmp_path / "ckpt" / "last.ckpt"),
                weights_only=False)
    names = {p.rsplit("/", 1)[1] for p in trainer.checkpoint_callback.best_k_models}
    assert "best_step_000010.ckpt" in names  # the pre-crash full validation still competes
    es = next(c for c in trainer.callbacks if isinstance(c, FullValidationEarlyStopping))
    assert es.min_delta == pytest.approx(-0.0005)  # Lightning stores it signed for mode=min


def test_clipping_telemetry_and_averaged_checkpoint_validation(shards, tmp_path):
    torch.manual_seed(0)
    module = make_module(20)
    dm = make_dm(shards)
    trainer = make_trainer(tmp_path, max_steps=20, clip=1e-3)  # tiny threshold: every step clips
    trainer.fit(module, datamodule=dm)
    df = _metrics(tmp_path)
    for key in ("train/grad_norm", "train/grad_norm_max", "train/clip_frac", "train/nonfinite_grad_steps"):
        assert key in df and df[key].notna().any(), key
    assert df["train/clip_frac"].dropna().eq(1.0).all()
    assert df["train/nonfinite_grad_steps"].dropna().eq(0).all()
    assert (df["train/grad_norm"].dropna() > 1e-3).all()  # logged before clipping

    files = list(trainer.checkpoint_callback.best_k_models)
    averaged = average_checkpoints(str(tmp_path / "ckpt"), module, top_k=2, checkpoint_files=files)
    dm.val_mode, module.val_kind = "full", "avg"  # what src/train.py does after averaging
    trainer.validate(module, datamodule=dm, ckpt_path=averaged, weights_only=False, verbose=False)
    m = trainer.callback_metrics
    assert float(m["val_avg/n_samples"]) == 24  # the full dev set, not the fast subset
    assert not [k for k in m if k.startswith(("val/", "val_fast/"))]  # logged only under val_avg/*
    assert set(trainer.checkpoint_callback.best_k_models) == set(files)  # validate() saves nothing


def test_fused_adamw_with_bf16_clips_gradients(shards, tmp_path):
    """Production pairs fused AdamW with bf16-mixed and clipping; Lightning's AMP plugin raised
    'does not allow for gradient clipping' for that pair until the module clipped itself."""
    torch.manual_seed(0)
    module = XLSRHFConformerTCMLitModule(
        optimizer=partial(torch.optim.AdamW, lr=1e-3, fused=True),
        scheduler=partial(get_cosine_schedule_with_warmup, num_warmup_steps=2, num_training_steps=10),
        args={"conformer": CONFORMER, "frontend": {"config": tiny_w2v_config()}}, eer_min_cell=1)
    norms = []

    class AfterClip(ModelCheckpoint.__mro__[-2]):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):  # after clip + step
            grads = [p.grad for p in pl_module.parameters() if p.grad is not None]
            norms.append(float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))))

    trainer = Trainer(accelerator="cpu", devices=1, max_steps=10, max_epochs=-1, precision="bf16-mixed",
                      gradient_clip_val=1e-3, limit_val_batches=0, logger=False, enable_checkpointing=False,
                      enable_progress_bar=False, enable_model_summary=False, callbacks=[AfterClip()])
    trainer.fit(module, datamodule=make_dm(shards))
    assert trainer.global_step == 10 and len(norms) == 10
    assert max(norms) <= 1e-3 * 1.01  # every step clipped to the threshold
