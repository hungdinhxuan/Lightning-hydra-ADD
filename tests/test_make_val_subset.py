import json
import subprocess
import sys
import tarfile
from pathlib import Path

from test_bucket_datamodule import SR, _write_corpus_shards, make_dm

ROOT = Path(__file__).resolve().parent.parent


def _run(src, out, per_cell=5, n_shards=3):
    subprocess.run([sys.executable, str(ROOT / "scripts/dec2026/make_val_subset.py"), "--shards",
                    str(src / "shards.txt"), "--shard-root", str(src), "--out-dir", str(out),
                    "--per-cell", str(per_cell), "--n-shards", str(n_shards)], check=True, capture_output=True)
    return json.loads((out / "summary.json").read_text())


def _keys(tar_paths):
    keys = []
    for p in tar_paths:
        with tarfile.open(p) as t:
            keys += [m.name.split(".")[0] for m in t if m.name.endswith(".json")]
    return keys


def test_subset_is_stratified_fixed_and_readable(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    names = (_write_corpus_shards(src, "big", "bona", 2, 30) + _write_corpus_shards(src, "small", "spoof", 1, 3)
             + _write_corpus_shards(src, "tts", "spoof", 2, 20))
    (src / "shards.txt").write_text("\n".join(names) + "\n")

    summary = _run(src, tmp_path / "a")
    assert summary["cells"] == {"big/bona": 5, "small/spoof": 3, "tts/spoof": 5}
    paths_a = (tmp_path / "a" / "dev_fast_shards.txt").read_text().split()
    assert len(paths_a) == 3

    _run(src, tmp_path / "b")  # same input + seed -> same subset
    paths_b = (tmp_path / "b" / "dev_fast_shards.txt").read_text().split()
    assert sorted(_keys(paths_a)) == sorted(_keys(paths_b))
    assert len(set(_keys(paths_a))) == 13  # no duplicates

    # the datamodule reads the subset like any dev shard set
    dm = make_dm(tmp_path / "a", val_shards=str(tmp_path / "a" / "dev_fast_shards.txt"),
                 bucket_boundaries_sec=[2.0], max_batch_seconds=8.0)
    seen = [k for b in dm.val_dataloader() for k in b[3]]
    assert sorted(seen) == sorted(_keys(paths_a))
    assert SR == 8000
