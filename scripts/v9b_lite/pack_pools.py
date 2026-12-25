"""Partial-spoof and replay pools for v9b_lite56_replay.yaml: copy their training clips to a remote host as blobs + index files.

Rows come from the training index only (never from a benchmark). usage: pack_pools.py <v8_train.tsv> <host> <remote data dir> <remote index dir>
"""
import concurrent.futures as cf
import subprocess
import sys
import tempfile

import pandas as pd

PARTIAL = ["partialspoof", "partialedit", "had", "vocsplice", "llamaps"]
BLOBS = 8


def read(clip):
    path, offset, size = clip
    with open(path, "rb") as f:
        if int(offset) < 0:  # a plain file, not a blob / tar member
            return f.read()
        f.seek(int(offset))
        return f.read(int(size))


def send(k):
    """Stream every BLOBS-th clip into one remote blob -> {(path, offset): (blob, offset, size)}."""
    rows, blob, pos, where = clips.iloc[k::BLOBS], f"{data_dir}/extra{k}.bin", 0, {}
    p = subprocess.Popen(["ssh", host, f"cat > {blob}"], stdin=subprocess.PIPE)
    todo = list(zip(rows.path, rows.offset, rows["size"]))
    with cf.ThreadPoolExecutor(12) as ex:
        for i in range(0, len(todo), 2000):  # bounded read-ahead
            for clip, b in zip(todo[i:i + 2000], ex.map(read, todo[i:i + 2000])):
                p.stdin.write(b)
                where[clip[:2]] = (blob, str(pos), str(len(b)))
                pos += len(b)
    p.stdin.close()
    assert p.wait() == 0, blob
    return where


index, host, data_dir, index_dir = sys.argv[1:5]
d = pd.read_csv(index, sep="\t", dtype=str, quoting=3, keep_default_na=False)
replayed = (d.corpus == "replaydf") | ((d.corpus == "echofake") & ((d.label == "bona") | d.unit.str.startswith("echofake:replay/")))
pools = {"partial_full": d[d.corpus.isin(PARTIAL)], "replay_full": d[replayed]}
clips = pd.concat(pools.values()).drop_duplicates(["path", "offset"]).sample(frac=1, random_state=0)
subprocess.check_call(["ssh", host, f"mkdir -p {data_dir}"])
with cf.ThreadPoolExecutor(BLOBS) as ex:
    where = {k: v for part in ex.map(send, range(BLOBS)) for k, v in part.items()}
with tempfile.TemporaryDirectory() as tmp:
    for name, x in pools.items():
        x = x.copy()
        x["path"], x["offset"], x["size"] = zip(*(where[c] for c in zip(x.path, x.offset)))
        x.to_csv(f"{tmp}/{name}.tsv", sep="\t", index=False, quoting=3)
        print(name, x.groupby(["corpus", "label"]).size().to_dict())
        subprocess.check_call(["rsync", "-a", f"{tmp}/{name}.tsv", f"{host}:{index_dir}/"])
print("GB", round(sum(int(v[2]) for v in where.values()) / 1e9, 1))
