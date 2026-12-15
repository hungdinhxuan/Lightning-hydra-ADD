import os

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

CONFIGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")


def _compose(experiment):
    os.environ.setdefault("PROJECT_ROOT", os.path.dirname(CONFIGS))
    with initialize_config_dir(config_dir=CONFIGS, version_base="1.3"):
        return compose("train.yaml", overrides=[f"experiment={experiment}"])


def test_production_config_is_consistent():
    cfg = _compose("dec2026/v6_hf_xlsr_tcm_bucket")
    t, cb = cfg.trainer, cfg.callbacks
    assert cfg.model.use_muon is False and cfg.model.compile_net is True
    assert t.val_check_interval == cb.validation_schedule.fast_every == 5000
    assert cb.validation_schedule.full_every == 20000 and t.check_val_every_n_epoch is None
    assert t.max_steps % 5000 == 0 and cfg.model.scheduler.num_training_steps == t.max_steps
    # selection by the cell-balanced macro EER, no early stopping, every full validation kept
    assert cb.model_checkpoint.monitor == "val/macro_eer_bal" and cb.model_checkpoint.save_top_k == -1
    assert cb.early_stopping is None
    assert cb.recovery_checkpoint.every_n_train_steps == 5000 and cb.recovery_checkpoint.save_weights_only is False
    assert t.strategy.broadcast_buffers is False and t.limit_val_batches == 1.0
    assert "v6.0.0" in cfg.data.train_shards and "v6.0.0" in cfg.data.fast_val_shards
    assert "evaluation" not in cfg.data.val_shards  # model selection uses development data only


@pytest.mark.parametrize("arm,muon", [("adamw", False), ("muon", True)])
def test_optimizer_ablation_arms_differ_only_in_optimizer(arm, muon):
    cfg = _compose(f"dec2026/v6_ablation_{arm}")
    other = _compose(f"dec2026/v6_ablation_{'muon' if arm == 'adamw' else 'adamw'}")
    assert cfg.model.use_muon is muon
    assert cfg.trainer.max_steps == 40000 and cfg.callbacks.early_stopping is None
    assert cfg.logger.wandb.name == f"v6_ablation_{arm}"  # W&B run names tell the arms apart
    a, b = (OmegaConf.to_container(c, resolve=False) for c in (cfg, other))
    for d in (a, b):
        d.pop("tags"), d["model"].pop("use_muon"), d["logger"]["wandb"].pop("name")
    assert a == b


def test_production_logs_to_csv_and_wandb_with_channel_augmentation():
    cfg = _compose("dec2026/v6_hf_xlsr_tcm_bucket")
    assert list(cfg.logger) == ["csv", "wandb"]  # csv first: trainer.log_dir (sampling_counts.json)
    assert cfg.logger.wandb.log_model is False  # checkpoints stay local
    methods = cfg.data.augmentation_methods
    assert {"background_noise_0_25_shard", "reverb_drywet_shard"} <= set(methods)
    assert cfg.data.augmentation_args.noise_path and cfg.data.augmentation_args.rir_path


def test_production_training_decisions():
    cfg = _compose("dec2026/v6_hf_xlsr_tcm_bucket")
    assert cfg.trainer.gradient_clip_val == 50.0 and cfg.trainer.gradient_clip_algorithm == "norm"
    assert cfg.model.loss_normalization == "utterance" and cfg.model.loss_utterance_norm > 0
    assert cfg.model.scheduler._target_.endswith("get_cosine_with_min_lr_schedule_with_warmup")
    assert cfg.model.scheduler.min_lr_rate == 0.1
    assert cfg.callbacks.early_stopping is None  # see the experiment yaml (2026-12-03)
