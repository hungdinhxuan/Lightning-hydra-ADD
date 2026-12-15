"""Write ``run_manifest.json`` (+ ``git_diff.patch``, ``pip_freeze.txt``) next to a training run.

Hydra already stores the composed config under ``.hydra/``; this adds what the
config cannot tell: the code (commit + uncommitted diff), the data (release version,
shard list hashes), the environment and the seeds actually used.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from typing import Any, Dict, Optional

import torch
from omegaconf import DictConfig, OmegaConf

ENV_KEYS = ("CUDA_VISIBLE_DEVICES", "DSD_REGISTRY_ROOT", "TELEPHONY_FFMPEG", "ADV_FILTER_BANK",
            "PYTORCH_CUDA_ALLOC_CONF", "NCCL_P2P_DISABLE", "OMP_NUM_THREADS")
PACKAGES = ("torch", "lightning", "transformers", "webdataset", "numpy", "soundfile", "hydra-core", "torchmetrics")


def _run(cmd, cwd: str) -> Optional[str]:
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True, timeout=60).stdout
    except Exception:  # noqa: BLE001 -- not a git checkout / git missing
        return None


def _sha256(path: str) -> Optional[str]:
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def _untracked_hashes(status: str, project_root: str) -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {}
    for line in status.splitlines():
        if not line.startswith("??"):
            continue
        rel = line[3:].strip()
        top = os.path.join(project_root, rel)
        paths = [top] if os.path.isfile(top) else [
            os.path.join(d, f) for d, _, files in os.walk(top) if "__pycache__" not in d for f in files]
        for path in paths:
            if path.endswith((".py", ".yaml", ".yml", ".txt", ".in", ".md", ".sh")):
                out[os.path.relpath(path, project_root)] = _sha256(path)
    return out


def _dataset_info(cfg: DictConfig) -> Dict[str, Any]:
    data = cfg.get("data", {})
    info: Dict[str, Any] = {"target": data.get("_target_")}
    for key in ("train_shards", "val_shards", "fast_val_shards"):
        spec = data.get(key)
        if spec is None:
            continue
        spec = str(spec)
        entry: Dict[str, Any] = {"spec": spec}
        if spec.endswith(".txt"):
            entry["sha256"] = _sha256(spec)
            try:
                with open(spec) as f:
                    entry["n_shards"] = sum(1 for line in f if line.strip() and not line.startswith("#"))
            except OSError:
                entry["n_shards"] = None
        match = re.search(r"/(v\d+\.\d+\.\d+)/", spec)
        if match:
            entry["dataset_version"] = match.group(1)
        info[key] = entry
    versions = {v["dataset_version"] for v in info.values() if isinstance(v, dict) and "dataset_version" in v}
    info["dataset_versions"] = sorted(versions)
    return info


def build_manifest(cfg: DictConfig, project_root: str) -> Dict[str, Any]:
    status = _run(["git", "status", "--porcelain"], project_root)
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    driver = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], project_root)
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "git": {
            "commit": (_run(["git", "rev-parse", "HEAD"], project_root) or "").strip() or None,
            "branch": (_run(["git", "rev-parse", "--abbrev-ref", "HEAD"], project_root) or "").strip() or None,
            "dirty": bool(status.strip()) if status is not None else None,
            # untracked code is not in git_diff.patch: pin it by content hash (commit before production runs)
            "untracked_sha256": _untracked_hashes(status or "", project_root),
        },
        "dataset": _dataset_info(cfg),
        "seeds": {
            "seed": cfg.get("seed"),
            "seed_everything_workers": True,
            "data_order_reproducible": False,
            "note": "webdataset resampled shards are seeded from pid/time/urandom; sample order is not "
                    "reproducible, model init and augmentation RNG follow `seed`",
        },
        "environment": {
            "hostname": socket.gethostname(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": packages,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
            "gpus": gpus,
            "nvidia_driver": sorted(set((driver or "").split())) or None,
            "env": {k: os.environ.get(k) for k in ENV_KEYS if os.environ.get(k) is not None},
        },
        "config": OmegaConf.to_container(cfg, resolve=True),
    }


def write_run_manifest(cfg: DictConfig, output_dir: str, project_root: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    manifest = build_manifest(cfg, project_root)
    path = os.path.join(output_dir, "run_manifest.json")
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    diff = _run(["git", "diff", "HEAD"], project_root)
    if diff:
        with open(os.path.join(output_dir, "git_diff.patch"), "w") as f:
            f.write(diff)
    freeze = _run([sys.executable, "-m", "pip", "freeze"], project_root) or _run(
        ["uv", "pip", "freeze", "--python", sys.executable], project_root)
    if freeze:
        with open(os.path.join(output_dir, "pip_freeze.txt"), "w") as f:
            f.write(freeze)
    return path
