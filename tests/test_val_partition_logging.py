"""Per-partition validation errors must be logged as values, not as Metrics.

Logging the MeanMetric object raised in the pipeline, 8 minutes into a run:
Lightning resolves a logged Metric back to the module attribute holding it, and
these trackers live in a plain dict. The values are logged at epoch end instead,
and the trackers reset so later checks are not dragged toward the first one.
"""

import sys
from pathlib import Path

import pytest
import torch
from torch import nn
from torchmetrics import MaxMetric, MeanMetric

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from src.models.v2.xlsr_conformertcm_mdt_module import XLSRConformertcmMDTLitModule


class Recorder(XLSRConformertcmMDTLitModule):
    """Captures self.log instead of routing it through a Trainer."""

    def __init__(self):
        nn.Module.__init__(self)
        self.logged = {}
        self.val_partition_error = {}
        # What the MDT parent hook reads before this one runs.
        self.val_acc = MeanMetric()
        self.val_acc(torch.tensor(0.9))
        self.val_loss = MeanMetric()
        self.val_loss(torch.tensor(0.5))
        self.val_acc_best = MaxMetric()
        self.val_loss_detail = {}
        self.val_view_acc = {}
        self.val_view_acc_best = {}
        self.batch_size = 32

    def log(self, name, value, **kwargs):
        self.logged[name] = float(value)


def _module(errors):
    module = Recorder()
    for name, values in errors.items():
        tracker = MeanMetric()
        for value in values:
            tracker(torch.tensor(value))
        module.val_partition_error[name] = tracker
    return module


def test_partition_errors_and_composite_are_logged():
    module = _module({"novel_spoof_fnr": [0.2, 0.4], "replay_bona_fpr": [0.1, 0.1]})

    XLSRConformertcmMDTLitModule.on_validation_epoch_end(module)

    assert module.logged["val/novel_spoof_fnr"] == pytest.approx(0.3)
    assert module.logged["val/replay_bona_fpr"] == pytest.approx(0.1)
    # The composite averages the two terms: (0.3 + 0.1) / 2.
    assert module.logged["val/composite"] == pytest.approx(0.2)


def test_composite_terms_can_be_configured():
    module = _module({"novel_spoof_fnr": [0.3], "novel_bona_fpr": [0.5],
                      "replay_spoof_fnr": [0.1], "replay_bona_fpr": [0.1]})
    module.composite_terms = ("novel_spoof_fnr", "novel_bona_fpr", "replay_spoof_fnr", "replay_bona_fpr")

    XLSRConformertcmMDTLitModule.on_validation_epoch_end(module)

    # All four partitions weigh the same: (0.3 + 0.5 + 0.1 + 0.1) / 4.
    assert module.logged["val/composite"] == pytest.approx(0.25)


def test_trackers_reset_between_validation_events():
    module = _module({"novel_spoof_fnr": [0.4]})
    XLSRConformertcmMDTLitModule.on_validation_epoch_end(module)

    module.val_partition_error["novel_spoof_fnr"](torch.tensor(0.2))
    XLSRConformertcmMDTLitModule.on_validation_epoch_end(module)

    # 0.2, not the 0.3 mean of both events.
    assert module.logged["val/novel_spoof_fnr"] == pytest.approx(0.2)
