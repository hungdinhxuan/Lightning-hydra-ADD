"""BF16 TensorRT engine (batch 1, 0.1-10 s) with the fbank pinned to FP32, plus its latency. usage: build_trt.py <onnx> <out.plan>
FP16 overflows in w2v-BERT and gives garbage scores: BF16 only."""
import os
import sys
import time

import numpy as np
import tensorrt as trt
import torch

onnx, plan = sys.argv[1:3]
log = trt.Logger(trt.Logger.ERROR)
if not os.path.exists(plan):
    B = trt.Builder(log)
    net = B.create_network(0)
    P = trt.OnnxParser(net, log)
    assert P.parse_from_file(onnx), [str(P.get_error(i)) for i in range(P.num_errors)]
    cfg = B.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    cfg.set_flag(trt.BuilderFlag.BF16)
    cfg.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    pinned = 0
    for i in range(net.num_layers):
        l = net.get_layer(i)
        types = [l.get_output(j).dtype for j in range(l.num_outputs)]
        if "/fbank/" in l.name and types and all(t in (trt.float32, trt.float16, trt.bfloat16) for t in types):
            pinned += 1
            l.precision = trt.float32
            for j in range(l.num_outputs):
                l.set_output_type(j, trt.float32)
    assert pinned, "no fbank layer found: layer names changed?"
    prof = B.create_optimization_profile()
    prof.set_shape(net.get_input(0).name, (1, 1600), (1, 64000), (1, 160000))
    cfg.add_optimization_profile(prof)
    s = B.build_serialized_network(net, cfg)
    assert s is not None
    with open(plan, "wb") as f:
        f.write(s)
    print("fbank layers pinned to FP32:", pinned)
from score_trt import Engine  # noqa: E402

e = Engine(plan)
for sec in (4, 5.31, 10):
    x = (np.random.default_rng(0).standard_normal(int(sec * 16000)) * 0.05).astype(np.float32)
    x = torch.from_numpy(x)[None].cuda()
    t = []
    for _ in range(230):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        e.execute(x)
        t.append(time.perf_counter() - t0)
    print(f"{sec} s: median {1e3 * np.median(t[30:]):.2f} ms", flush=True)
print("MB", round(os.path.getsize(plan) / 2**20))
