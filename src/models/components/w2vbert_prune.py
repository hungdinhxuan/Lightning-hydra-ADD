"""Structured pruning of a w2v-BERT encoder: units with the least first-order importance are removed step by step.

Prunable units of every conformer block: attention heads, FFN hidden units (both FFNs) and conv-module channels.
The hidden size (1024) is untouched, so pooling, head and the distillation features keep their shapes.
``Gates`` masks the units during training, ``shrink`` removes the closed ones, and ``fit_shapes`` resizes a freshly
built model to a shrunk state dict, so no separate architecture file is needed.

Hard-concrete gates (DPHuBERT) were tried first: they overshot 56M to 43M and emptied blocks 5-11 of 12.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn

FLOOR = {"ffn1": 256, "ffn2": 256, "heads": 2, "conv": 128}  # units every block keeps by default


class PrunedLayerNorm(nn.Module):
    """LayerNorm over the kept channels of a ``full``-channel vector whose other channels are zero."""

    def __init__(self, dim: int, full: int, eps: float) -> None:
        super().__init__()
        self.weight, self.bias = nn.Parameter(torch.ones(dim)), nn.Parameter(torch.zeros(dim))
        self.full, self.eps = full, eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            y = x.float()
            mean = y.sum(-1, keepdim=True) / self.full
            var = y.pow(2).sum(-1, keepdim=True) / self.full - mean.pow(2)
            return ((y - mean) * torch.rsqrt(var.clamp(min=0) + self.eps) * self.weight + self.bias).to(x.dtype)


def _units(layer: nn.Module):
    """(name, gated modules [(module, dim)], units, width of a unit, parameters of a unit) of one block."""
    a, c, d = layer.self_attn, layer.conv_module, layer.self_attn.linear_out.out_features
    for name in ("ffn1", "ffn2"):
        f = getattr(layer, name)
        yield name, [(f.output_dense, -1)], f.output_dense.in_features, 1, 2 * d + 1
    h = a.head_size
    yield "heads", [(a.linear_out, -1)], a.linear_out.in_features // h, h, h * (4 * d + 3)
    k = c.depthwise_conv.kernel_size[0]
    yield "conv", [(c.depthwise_conv, 1), (c.pointwise_conv2, 1)], c.depthwise_conv.in_channels, 1, 3 * d + k + 2


class Gates(nn.Module):
    """A 0/1 mask per unit, applied as input scaling through forward pre-hooks.

    ``score`` is a running mean of (dLoss/dmask)^2, the squared first-order change of the loss when the unit is removed.
    """

    def __init__(self, encoder: nn.Module, floor: Optional[Dict[str, int]] = None, decay: float = 0.98) -> None:
        super().__init__()
        self.info, self.z, self.floor, self.decay = [], [], floor or FLOOR, decay
        for i, layer in enumerate(encoder.encoder.layers):
            for name, targets, n, width, cost in _units(layer):
                g = len(self.info)
                self.info.append((i, name, n, width, cost))
                self.register_buffer(f"mask{g}", torch.ones(n))
                self.register_buffer(f"score{g}", torch.zeros(n))
                for m, dim in targets:
                    m.register_forward_pre_hook(lambda _, x, g=g, w=width, dim=dim: (self._scale(x[0], g, w, dim),))
        encoder.register_forward_pre_hook(lambda *_: self.draw())

    def mask(self, g: int) -> torch.Tensor:
        return getattr(self, f"mask{g}")

    def score(self, g: int) -> torch.Tensor:
        return getattr(self, f"score{g}")

    def _scale(self, x: torch.Tensor, g: int, width: int, dim: int) -> torch.Tensor:
        z = self.z[g].repeat_interleave(width).to(x.dtype)
        return x * (z if dim == -1 else z[:, None])

    def draw(self) -> None:
        """New mask leaves for this forward pass, after adding the gradients of the last one to the scores."""
        for g, z in enumerate(self.z):
            if z.grad is not None:
                self.score(g).mul_(self.decay).add_(z.grad.float().pow(2), alpha=1 - self.decay)
        self.z = [self.mask(g).clone().requires_grad_(self.training) for g in range(len(self.info))]

    def open_params(self) -> int:
        return sum(int(self.mask(g).sum()) * cost for g, (*_, cost) in enumerate(self.info))

    @torch.no_grad()
    def prune_to(self, target: float) -> None:
        """Close the open units with the lowest score per parameter until at most ``target`` parameters are open."""
        value, cost, where = [], [], []
        for g, (_, name, n, _, c) in enumerate(self.info):
            s = self.score(g).masked_fill(self.mask(g) == 0, -1)
            ix = s.argsort(descending=True)[min(self.floor[name], n) :]
            ix = ix[self.mask(g)[ix] > 0]
            value.append(s[ix] / c), cost.append(torch.full_like(s[ix], c, dtype=torch.float64))
            where.append(torch.stack([torch.full_like(ix, g), ix], 1))
        value, cost, where = torch.cat(value), torch.cat(cost), torch.cat(where)
        order = value.argsort()
        before = cost[order].cumsum(0) - cost[order]  # parameters already closed when a unit's turn comes
        for g, u in where[order[before < self.open_params() - target]].tolist():
            self.mask(g)[u] = 0


@torch.no_grad()
def shrink(net: Dict[str, torch.Tensor], gates: Gates) -> Dict[str, torch.Tensor]:
    """State dict of the network without its closed units."""
    out = dict(net)
    for g, (i, name, _, width, _) in enumerate(gates.info):
        ix = gates.mask(g).cpu().nonzero().flatten()
        ix = (ix[:, None] * width + torch.arange(width)).flatten()
        p = f"encoder.encoder.layers.{i}."

        def cut(key, index, dim=0):
            out[p + key] = out[p + key].cpu().index_select(dim, index).contiguous()

        if name == "heads":
            for q in ("linear_q", "linear_k", "linear_v"):
                cut(f"self_attn.{q}.weight", ix), cut(f"self_attn.{q}.bias", ix)
            cut("self_attn.linear_out.weight", ix, 1)
        elif name == "conv":
            full = net[p + "conv_module.pointwise_conv1.weight"].shape[0] // 2
            cut("conv_module.pointwise_conv1.weight", torch.cat([ix, ix + full]))  # GLU halves
            cut("conv_module.depthwise_conv.weight", ix)
            cut("conv_module.depthwise_layer_norm.weight", ix), cut("conv_module.depthwise_layer_norm.bias", ix)
            cut("conv_module.pointwise_conv2.weight", ix, 1)
        else:
            cut(f"{name}.intermediate_dense.weight", ix), cut(f"{name}.intermediate_dense.bias", ix)
            cut(f"{name}.output_dense.weight", ix, 1)
    return out


def fit_shapes(model: nn.Module, state: Dict[str, torch.Tensor]) -> None:
    """Resize the blocks and the head of an unpruned ``model`` to ``state``'s shapes (weights are loaded afterwards)."""
    for name in ("proj", "cls"):
        seq = getattr(model, name)
        for i, m in enumerate(seq):
            if isinstance(m, nn.Linear):
                n_out, n_in = state[f"{name}.{i}.weight"].shape
                seq[i] = nn.Linear(n_in, n_out)
    for i, layer in enumerate(model.encoder.encoder.layers):
        p = f"encoder.encoder.layers.{i}."
        for f in ("ffn1", "ffn2"):
            m, n = getattr(layer, f), state[f"{p}{f}.intermediate_dense.weight"].shape[0]
            m.intermediate_dense, m.output_dense = nn.Linear(m.intermediate_dense.in_features, n), nn.Linear(n, m.output_dense.out_features)
        a, n = layer.self_attn, state[p + "self_attn.linear_q.weight"].shape[0]
        d = a.linear_out.out_features
        a.linear_q, a.linear_k, a.linear_v, a.linear_out = nn.Linear(d, n), nn.Linear(d, n), nn.Linear(d, n), nn.Linear(n, d)
        a.num_heads = n // a.head_size
        c, n = layer.conv_module, state[p + "conv_module.depthwise_conv.weight"].shape[0]
        c.pointwise_conv1 = nn.Conv1d(d, 2 * n, 1, bias=False)
        c.depthwise_conv = nn.Conv1d(n, n, c.depthwise_conv.kernel_size[0], groups=n, bias=False)
        c.depthwise_layer_norm = PrunedLayerNorm(n, d, c.layer_norm.eps)
        c.pointwise_conv2 = nn.Conv1d(n, d, 1, bias=False)
