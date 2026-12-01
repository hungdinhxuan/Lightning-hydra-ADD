"""`use_lora` must actually inject adapters, not just filter the optimizer.

Before `_maybe_apply_lora` existed, `use_lora=True` reached
`configure_lora_optimizers`, which selects parameters by `requires_grad`. With
no adapter ever injected every parameter still qualified, so the LoRA path
trained the full model and reported nothing unusual.
"""

import pytest
import torch.nn as nn

from src.models.xlsr_conformertcm_baseline_multiview_module import (
    XLSRConformerTCMLitModule,
)


class TinyNet(nn.Module):
    """Just enough projection layers for LoRA to target."""

    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(16, 16)
        self.k_proj = nn.Linear(16, 16)
        self.v_proj = nn.Linear(16, 16)

    def forward(self, x):
        return self.v_proj(self.k_proj(self.q_proj(x)))


ADAPTER_ARGS = {
    "adapter": {
        "r": 4,
        "target_modules": ["q_proj", "v_proj", "k_proj"],
        "lora_alpha": 8,
        "lora_dropout": 0.0,
        "modules_to_save": "",
    }
}


def make_module(use_lora):
    """A module with just the attributes `_maybe_apply_lora` touches.

    Going through `__init__` would build the real XLSRConformerTCM and load the
    XLSR checkpoint, which this has no need for.
    """
    module = object.__new__(XLSRConformerTCMLitModule)
    nn.Module.__init__(module)
    module.use_lora = use_lora
    module.net = TinyNet()
    return module


def param_counts(net):
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return trainable, sum(p.numel() for p in net.parameters())


def test_use_lora_false_leaves_net_untouched():
    module = make_module(use_lora=False)
    module._maybe_apply_lora(ADAPTER_ARGS)

    trainable, total = param_counts(module.net)
    assert isinstance(module.net, TinyNet)
    assert trainable == total


def test_use_lora_true_wraps_and_freezes_base_weights():
    module = make_module(use_lora=True)
    module._maybe_apply_lora(ADAPTER_ARGS)

    trainable, total = param_counts(module.net)
    assert not isinstance(module.net, TinyNet), "net was not wrapped"
    assert 0 < trainable < total, f"base weights not frozen: {trainable}/{total}"

    trainable_names = [n for n, p in module.net.named_parameters() if p.requires_grad]
    assert trainable_names
    assert all("lora" in name.lower() for name in trainable_names), (
        f"non-adapter parameters left trainable: {trainable_names}"
    )


def test_missing_adapter_config_raises():
    """Silently full-finetuning when the config is absent is the failure mode
    this whole change exists to remove, so it must raise instead."""
    module = make_module(use_lora=True)
    with pytest.raises(ValueError, match="adapter"):
        module._maybe_apply_lora({})


def test_lora_optimizer_covers_only_adapter_params():
    """`configure_lora_optimizers` referenced four attributes this module never
    sets -- weight_decay, learning_rate, optimizer_kwargs, scheduler_kwargs --
    so the first LoRA run died in `trainer.fit` with AttributeError after the
    adapters had already been injected."""
    import torch

    module = make_module(use_lora=True)
    module._maybe_apply_lora(ADAPTER_ARGS)

    module.hparams["optimizer"] = lambda params: torch.optim.AdamW(params, lr=1e-4)
    module.hparams["scheduler"] = None

    conf = module.configure_lora_optimizers()

    in_optimizer = sum(
        p.numel() for g in conf["optimizer"].param_groups for p in g["params"]
    )
    trainable, total = param_counts(module.net)
    assert in_optimizer == trainable, f"{in_optimizer} != {trainable}"
    assert in_optimizer < total
