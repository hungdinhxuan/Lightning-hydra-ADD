"""Score a list with a TensorRT engine, one clip per call. usage: score_trt.py <plan> <list> <out.tsv> [shard] [shards]"""
import sys
import time

import tensorrt as trt
import torch
from common import read_clip, read_list, score_line


class Engine:
    def __init__(self, plan):
        with open(plan, "rb") as f:
            self.engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(f.read())
        self.ctx, self.stream = self.engine.create_execution_context(), torch.cuda.Stream()
        self.inp, out = self.engine.get_tensor_name(0), self.engine.get_tensor_name(1)
        dtype = {trt.float16: torch.float16, trt.bfloat16: torch.bfloat16}.get(self.engine.get_tensor_dtype(out), torch.float32)
        self.y = torch.zeros((1, 2), device="cuda", dtype=dtype)
        self.ctx.set_tensor_address(out, self.y.data_ptr())

    def execute(self, x):
        self.ctx.set_input_shape(self.inp, tuple(x.shape))
        self.ctx.set_tensor_address(self.inp, x.data_ptr())
        torch.cuda.synchronize()
        assert self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()

    def __call__(self, clip):
        self.execute(torch.from_numpy(clip)[None].cuda())
        return self.y[0].float().tolist()


class Clips(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        try:
            return i, torch.from_numpy(read_clip(self.rows[i][1]))
        except Exception as e:
            print("LOAD FAIL", self.rows[i][1], repr(e)[:100], flush=True)
            return i, None


if __name__ == "__main__":
    plan, lst, out = sys.argv[1:4]
    shard, shards = (int(a) for a in sys.argv[4:6]) if len(sys.argv) > 4 else (0, 1)
    rows, engine, t0, fails = read_list(lst)[shard::shards], Engine(plan), time.time(), 0
    with open(out, "w") as o:
        for i, x in torch.utils.data.DataLoader(Clips(rows), batch_size=None, num_workers=12, prefetch_factor=32):
            if x is None:
                fails += 1
            else:
                o.write(score_line(rows[i][0], engine(x.numpy())))
    print(f"done {len(rows)} fails {fails} in {time.time() - t0:.0f}s")
