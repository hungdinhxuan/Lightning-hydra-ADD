#!/usr/bin/env python3
"""Merge a PEFT LoRA checkpoint dir into its base and save a raw state_dict.

The output loads with `net.load_state_dict(..., strict=True)`, which is the format
inference_release's models/tcm_mdt.pt uses, so it can be exported to ONNX/TensorRT as is.

python scripts/export_merged_lora.py --adapter_path <run>/checkpoints/epoch_002.ckpt \
    --base_ckpt pretrained/May_21_2026_TCM_MDT.pt --out merged.pt
"""
import argparse

import rootutils
import torch

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from peft import PeftModel  # noqa: E402

from src.models.components.xlsr_conformertcm_baseline import Model  # noqa: E402

CONFORMER = dict(emb_size=144, heads=4, kernel_size=31, n_encoders=4, type="conv", pooling="first")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter_path", required=True)
    p.add_argument("--base_ckpt", required=True)
    p.add_argument("--ssl_pretrained_path", default="pretrained/xlsr2_300m.pt")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    net = Model(CONFORMER, a.ssl_pretrained_path)
    base = torch.load(a.base_ckpt, map_location="cpu", weights_only=False)
    base = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in base.items()}
    net.load_state_dict(base, strict=True)
    merged = PeftModel.from_pretrained(net, a.adapter_path).merge_and_unload()
    state = merged.state_dict()
    # Same keys as the base, or the service's strict load fails.
    assert set(state) == set(base), set(state) ^ set(base)
    torch.save(state, a.out)
    changed = sum(not torch.equal(state[k], base[k]) for k in state)
    print(f"wrote {a.out}: {len(state)} tensors, {changed} changed by the adapter")


if __name__ == "__main__":
    main()
