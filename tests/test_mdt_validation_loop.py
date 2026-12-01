"""Run the MDT module's validation loop through a real Trainer.

The partitioned validation this module was written for only exists when several
val dataloaders are attached, and everything that broke it broke inside
Lightning's logging rules rather than in our arithmetic: a Metric logged from a
plain dict, then the same metric name arriving from three dataloaders. Both
failures cost a pipeline run each to find. This test attaches three partitions
to a Trainer with a stub network, so they surface in seconds.
"""

import sys
from functools import partial
from pathlib import Path

import lightning as L
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from src.models.v2.xlsr_conformertcm_mdt_module import XLSRConformertcmMDTLitModule

VIEWS = ["1", "2"]
PARTITIONS = ["novel_spoof", "replay_spoof", "replay_bona"]


class StubNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(16, 2)

    def forward(self, x):
        return self.fc(x)


class StubModule(XLSRConformertcmMDTLitModule):
    def init_model(self, **kwargs):
        return StubNet()


class MultiViewDataset(Dataset):
    def __init__(self, label, size=4):
        self.label = label
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return idx

    @staticmethod
    def collate(label):
        def _collate(indices):
            n = len(indices)
            return {
                view: (torch.randn(n, 16), torch.full((n,), label, dtype=torch.long))
                for view in VIEWS
            }

        return _collate


class PartitionedDataModule(L.LightningDataModule):
    """Three validation partitions, as ReplayDataModule hands over."""

    val_partitions = PARTITIONS

    def _loader(self, label):
        dataset = MultiViewDataset(label)
        return DataLoader(dataset, batch_size=2, collate_fn=MultiViewDataset.collate(label))

    def train_dataloader(self):
        return self._loader(0)

    def val_dataloader(self):
        # novel spoof, replay spoof, replay bona fide.
        return [self._loader(0), self._loader(0), self._loader(1)]


def _module(adapter_type=None, args=None):
    return StubModule(
        optimizer=partial(torch.optim.AdamW, lr=1e-4),
        scheduler=None,
        args=args or {"conformer": {}},
        adapter_type=adapter_type,
        weighted_views={view: 1 for view in VIEWS},
        cross_entropy_weight=[0.4, 0.6],
        ssl_pretrained_path="unused-by-the-stub",
    )


def test_validation_loop_logs_pooled_and_per_partition_metrics(tmp_path):
    module = _module()
    trainer = L.Trainer(
        max_epochs=1,
        limit_train_batches=2,
        limit_val_batches=2,
        num_sanity_val_steps=2,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )

    trainer.fit(module, datamodule=PartitionedDataModule())

    logged = trainer.callback_metrics
    assert "val/loss" in logged
    # One error rate per partition that has a name in PARTITION_METRIC.
    assert "val/novel_spoof_fnr" in logged
    assert "val/replay_bona_fpr" in logged
    assert "val/composite" in logged


def test_lora_fit_leaves_a_merged_checkpoint(tmp_path):
    """The pipeline exports the newest *.ckpt; for a LoRA run that must be the
    merged one, not the peft-wrapped checkpoint the benchmark cannot load."""
    module = _module(
        adapter_type="lora",
        args={
            "conformer": {},
            "adapter": {
                "r": 4,
                "lora_alpha": 4,
                "lora_dropout": 0.0,
                "target_modules": ["fc"],
                "modules_to_save": [],
            },
        },
    )
    trainer = L.Trainer(
        max_epochs=1,
        limit_train_batches=2,
        limit_val_batches=2,
        num_sanity_val_steps=0,
        accelerator="cpu",
        logger=False,
        default_root_dir=str(tmp_path),
        enable_progress_bar=False,
    )

    trainer.fit(module, datamodule=PartitionedDataModule())

    merged = list(tmp_path.rglob("merged_last.ckpt"))
    assert merged, list(tmp_path.rglob("*.ckpt"))
    state_dict = torch.load(merged[0], weights_only=False)["state_dict"]
    assert all(key.startswith("net.") for key in state_dict)
    # Merged, so no adapter tensors survive into the exported checkpoint.
    assert not any("lora_" in key for key in state_dict)
