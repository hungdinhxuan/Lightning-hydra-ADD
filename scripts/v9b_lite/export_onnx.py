"""Student checkpoint -> ONNX, audio [batch, time] -> logits [batch, 2] (spoof, bona). usage: export_onnx.py <ckpt> <out.onnx>"""
import sys

import torch
import transformers.models.wav2vec2_bert.modeling_wav2vec2_bert as MB
from common import load_model


def gather_rel_pos(mod, q, k, *_, **__):
    """Relative-key attention scores by gather: same values as the original einsum, faster in TensorRT."""
    b, h, _, _ = q.shape
    left, right = mod.left_max_position_embeddings, mod.right_max_position_embeddings
    n = left + right + 1
    r = torch.arange(k.shape[2], device=q.device)
    i = torch.clamp(r[None, :] - r[:, None], -left, right) + left + r[:, None] * n
    return q, torch.matmul(q, mod.distance_embedding.weight.to(q.dtype).t()).reshape(b, h, -1)[:, :, i] * mod.scaling


ckpt, out = sys.argv[1:3]
m = load_model(ckpt, attn="eager")
with torch.no_grad():
    x = torch.randn(1, 5 * 16000) * 0.05
    y = m(x)
    MB._apply_relative_key_position_encoding = gather_rel_pos
    assert (m(x) - y).abs().max() < 1e-3
    torch.onnx.export(m, (torch.randn(2, 64000) * 0.05,), out, input_names=["audio"], output_names=["logits"], opset_version=17,
                      dynamic_axes={"audio": {0: "batch", 1: "time"}, "logits": {0: "batch"}}, do_constant_folding=True, dynamo=False)
print("exported", sum(p.numel() for p in m.parameters()) / 1e6, "M params")
