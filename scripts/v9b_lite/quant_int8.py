"""FP32 ONNX -> dynamic INT8 for ONNX Runtime on CPU / mobile. usage: quant_int8.py <model.onnx> <out.onnx>

1x1 convolutions are rewritten as MatMul so their weights become INT8 too. FP32 stay: fbank, depthwise convolution, norms and
``feature_projection`` (0.16M weights, but 65% of the INT8 margin error: its input range is set by outlier fbank values).
"""
import os
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic

KEEP_FP32 = ("fbank", "feature_projection")


def is_pointwise(n, weights):
    if n.op_type != "Conv" or n.input[1] not in weights or list(weights[n.input[1]].dims)[2:] != [1]:
        return False
    a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
    return a.get("group", 1) == 1 and a.get("strides", [1]) == [1] and not any(a.get("pads", [0]))


src, out = sys.argv[1:3]
model = onnx.load(src)
graph = model.graph
weights = {i.name: i for i in graph.initializer}
nodes = []
for n in graph.node:
    if not is_pointwise(n, weights):
        nodes.append(n)
        continue
    name = n.name.replace("/", "_")
    w = numpy_helper.to_array(weights[n.input[1]])[:, :, 0].T
    graph.initializer.append(numpy_helper.from_array(np.ascontiguousarray(w), f"{name}_w"))
    nodes.append(helper.make_node("Transpose", [n.input[0]], [f"{name}_t"], f"{name}_T1", perm=[0, 2, 1]))
    nodes.append(helper.make_node("MatMul", [f"{name}_t", f"{name}_w"], [f"{name}_mm"], f"{name}_MatMul"))
    y = f"{name}_mm"
    if len(n.input) > 2:
        nodes.append(helper.make_node("Add", [y, n.input[2]], [f"{name}_add"], f"{name}_Add"))
        y = f"{name}_add"
    nodes.append(helper.make_node("Transpose", [y], [n.output[0]], f"{name}_T2", perm=[0, 2, 1]))
used = {x for n in nodes for x in n.input}
kept = [i for i in graph.initializer if i.name in used]
del graph.node[:], graph.initializer[:]
graph.node.extend(nodes)
graph.initializer.extend(kept)
onnx.checker.check_model(model)
names = {i.name for i in kept}
todo = [n.name for n in nodes if n.op_type in ("MatMul", "Gemm") and n.input[1] in names and not any(k in n.name for k in KEEP_FP32)]
tmp = f"{out}.fp32.onnx"
onnx.save(model, tmp)
quantize_dynamic(tmp, out, nodes_to_quantize=todo, op_types_to_quantize=["MatMul", "Gemm"], per_channel=True,
                 weight_type=QuantType.QInt8, extra_options={"MatMulConstBOnly": True})
os.remove(tmp)
print("INT8 layers", len(todo), "MB", round(os.path.getsize(src) / 1e6, 1), "->", round(os.path.getsize(out) / 1e6, 1))
