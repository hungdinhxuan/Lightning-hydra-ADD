"""Save N augmented training batches for obs_prune.py. usage: calib_batches.py <out.pt> <n batches> [experiment]
Needs the environment of the experiment (V8_INDEX_DIR, TEACHER_CKPT, STUDENT_CKPT, ...). 130 batches = 8.2 h were used."""
import os
import sys

import rootutils

root = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
os.environ.setdefault("PROJECT_ROOT", str(root))
import hydra
import torch
from hydra import compose, initialize_config_dir

if __name__ == "__main__":
    out, n = sys.argv[1], int(sys.argv[2])
    exp = sys.argv[3] if len(sys.argv) > 3 else "dec2026/v9b_lite56_ft"
    with initialize_config_dir(str(root / "configs"), version_base="1.3"):
        cfg = compose("train.yaml", overrides=[f"experiment={exp}"])
    dm = hydra.utils.instantiate(cfg.data)
    dm.setup("fit")
    batches = []
    for wav, lengths, label, *_ in dm.train_dataloader():
        batches.append((wav.half(), lengths, label))
        if len(batches) == n:
            break
    torch.save(batches, out)
    print("saved", n, "batches,", round(sum(int(b[1].sum()) for b in batches) / 16000 / 3600, 2), "h", flush=True)
    os._exit(0)  # do not wait for the persistent loader workers
