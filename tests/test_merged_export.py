"""A LoRA run must leave behind a checkpoint the benchmark can actually load.

The run's own checkpoint holds a peft-wrapped net, whose keys carry
`base_model.model.` prefixes. `load_ln_model_weights` skips every key that does
not start with `net.`, so it finds nothing and raises -- which is how a LoRA arm
reaches scoring and produces an empty result table.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from peft import LoraConfig, get_peft_model
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from src.models.base.adapter_module import AdapterLitModule
from src.utils.utils import load_ln_model_weights


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(8, 8)
        self.head = nn.Linear(8, 2)

    def forward(self, x):
        return self.head(self.q_proj(x))


def _module(net, dirpath):
    """An AdapterLitModule with only what on_train_end reads.

    __init__ builds metrics and an optimizer partial, none of which the export
    touches.
    """
    module = object.__new__(AdapterLitModule)
    nn.Module.__init__(module)  # so assigning .net registers a submodule
    module.use_adapter = True
    module.net = net
    # `trainer` is a read-only property that reads these three; LightningModule's
    # __init__ would set them.
    module._fabric = None
    module._jit_is_scripting = False
    module._trainer = SimpleNamespace(
        checkpoint_callback=SimpleNamespace(dirpath=str(dirpath))
    )
    return module


def test_merged_checkpoint_loads_into_the_bare_model(tmp_path):
    peft_net = get_peft_model(
        TinyNet(), LoraConfig(r=4, lora_alpha=4, target_modules=["q_proj"])
    )
    # Non-zero LoRA B, or merging is a no-op and the test would pass on a model
    # that never learned anything.
    for name, param in peft_net.named_parameters():
        if "lora_B" in name:
            nn.init.normal_(param, std=0.1)

    _module(peft_net, tmp_path).on_train_end()

    checkpoint = torch.load(tmp_path / "merged_last.ckpt", weights_only=False)
    assert all(k.startswith("net.") for k in checkpoint["state_dict"])

    # strict=True inside, so this raises unless every key lines up.
    loaded = load_ln_model_weights(TinyNet(), checkpoint["state_dict"])

    x = torch.randn(3, 8)
    peft_net.eval()
    loaded.eval()
    with torch.no_grad():
        assert torch.allclose(loaded(x), peft_net(x), atol=1e-5)


def test_no_export_without_an_adapter(tmp_path):
    module = _module(TinyNet(), tmp_path)
    module.use_adapter = False
    module.on_train_end()
    assert not list(tmp_path.iterdir())
