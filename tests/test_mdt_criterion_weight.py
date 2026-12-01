"""cross_entropy_weight from the config must reach the loss.

The branches in init_criteria were inverted: a configured weight was discarded
for [1.0, 1.0], and the unconfigured path called torch.tensor(None). Every MDT
run trained unweighted while its config said otherwise.
"""

import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from src.models.base.mdt_module import MDTLitModule


def _criterion(**kwargs):
    module = object.__new__(MDTLitModule)
    nn.Module.__init__(module)
    MDTLitModule.init_criteria(module, **kwargs)
    return module.criterion


def test_configured_weight_reaches_the_loss():
    criterion = _criterion(cross_entropy_weight=[0.4, 0.6])
    assert torch.equal(criterion.weight, torch.tensor([0.4, 0.6]))


def test_unconfigured_weight_is_uniform():
    criterion = _criterion()
    assert torch.equal(criterion.weight, torch.tensor([1.0, 1.0]))
