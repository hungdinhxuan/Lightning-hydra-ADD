"""Score a list with ONNX Runtime on CPU, one clip per call, one thread per process.
usage: score_ort.py <onnx> <list> <out.tsv> <processes>  |  score_ort.py <onnx> latency"""
import multiprocessing as mp
import sys
import time

import numpy as np
import onnxruntime as ort
from common import read_clip, read_list, score_line


def session(path):
    global S
    o = ort.SessionOptions()
    o.intra_op_num_threads = o.inter_op_num_threads = 1
    S = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


def score(row):
    try:
        return score_line(row[0], S.run(None, {"audio": read_clip(row[1])[None]})[0][0])
    except Exception as e:
        print("LOAD FAIL", row[1], repr(e)[:150], flush=True)
        return None


if __name__ == "__main__":
    if sys.argv[2] == "latency":
        session(sys.argv[1])
        for sec in (4, 10):
            x = (np.random.default_rng(0).standard_normal((1, 16000 * sec)) * 0.05).astype("float32")
            t = []
            for _ in range(8):
                t0 = time.perf_counter()
                S.run(None, {"audio": x})
                t.append(time.perf_counter() - t0)
            print(f"{sec} s: median {1e3 * np.median(t[1:]):.0f} ms on one thread")
        sys.exit()
    rows, t0, fails = read_list(sys.argv[2]), time.time(), 0
    with mp.Pool(int(sys.argv[4]), session, (sys.argv[1],)) as p, open(sys.argv[3], "w") as o:
        for line in p.imap_unordered(score, rows, 8):
            if line is None:
                fails += 1
            else:
                o.write(line)
    print(f"done {len(rows)} fails {fails} in {time.time() - t0:.0f}s")
