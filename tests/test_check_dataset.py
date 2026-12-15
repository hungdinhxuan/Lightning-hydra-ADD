import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import webdataset as wds

ROOT = Path(__file__).resolve().parent.parent
SR = 16000


def _build(tmp, n=20):
    rows = []
    for split in ("train", "dev"):
        with wds.TarWriter(str(tmp / f"{split}-000000.tar")) as sink:
            for i in range(n):
                key = f"{split}{i:03d}"
                wav = np.random.default_rng(hash(key) % 2**32).standard_normal(SR).astype(np.float32) * 0.1
                buf = io.BytesIO()
                sf.write(buf, wav, SR, format="FLAC")
                row = {"utt_id": key, "label": "bona" if i % 2 else "spoof", "new_subset": split,
                       "raw_sha256": f"sha_{key}", "duration": 1.0, "raw_path": f"raw_data/development/c{i % 3}/{key}.wav",
                       "group": f"c{i % 3}", "speaker": f"spk_{split}_{i}"}
                sink.write({"__key__": key, "flac": buf.getvalue(), "json": json.dumps(row).encode()})
                rows.append(row)
        (tmp / f"{split}.txt").write_text(f"{split}-000000.tar\n")
    df = pd.DataFrame(rows)
    for split in ("train", "dev"):
        df[df.new_subset.eq(split)].to_parquet(tmp / f"{split}.parquet")
    (tmp / "eval").mkdir()
    pd.DataFrame({"raw_sha256": ["other"], "raw_path": ["raw_data/evaluation/X/a.wav"]}).to_parquet(
        tmp / "eval" / "x_eval.parquet")
    return df


def _check(tmp):
    proc = subprocess.run([sys.executable, str(ROOT / "scripts/dec2026/check_dataset.py"), "--manifest-dir", str(tmp),
                           "--shard-root", str(tmp), "--train-shards", str(tmp / "train.txt"), "--dev-shards",
                           str(tmp / "dev.txt"), "--eval-manifest-dir", str(tmp / "eval"), "--out-dir",
                           str(tmp / "out"), "--audio-frac", "1.0", "--workers", "1"], capture_output=True, text=True)
    report = json.loads((tmp / "out" / "dataset_check.json").read_text())
    return proc.returncode, {i["check"]: i["level"] for i in report["items"]}


def test_clean_release_passes(tmp_path):
    _build(tmp_path)
    code, levels = _check(tmp_path)
    assert code == 0, levels
    assert levels["eval.leakage"] == "PASS" and levels["audio"] == "PASS"
    assert levels["shards.train"] == "PASS" and levels["shards.dev"] == "PASS"


def test_leakage_duplicates_and_sidecar_mismatch_fail(tmp_path):
    df = _build(tmp_path)
    dev = df[df.new_subset.eq("dev")].copy()
    dev.loc[dev.index[0], "raw_sha256"] = "sha_train000"  # same content as a train row
    dev.loc[dev.index[1], "label"] = "spoof" if dev.loc[dev.index[1], "label"] == "bona" else "bona"
    dev.to_parquet(tmp_path / "dev.parquet")
    pd.DataFrame({"raw_sha256": ["sha_train005"], "raw_path": ["x"]}).to_parquet(tmp_path / "eval" / "y_eval.parquet")
    code, levels = _check(tmp_path)
    assert code == 1
    assert levels["manifest.content_dup"] == "FAIL"
    assert levels["eval.leakage"] == "FAIL"
    assert levels["shards.dev.sidecar"] == "FAIL"
