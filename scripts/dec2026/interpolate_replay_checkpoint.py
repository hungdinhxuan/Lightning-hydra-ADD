"""Interpolate two compatible Lightning replay checkpoints as a weights-only model."""

import argparse
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("adapted", type=Path)
    parser.add_argument("fraction", type=float)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not 0 < args.fraction < 1:
        raise ValueError("Specify a fraction between 0 and 1")
    base = torch.load(args.base, map_location="cpu", mmap=True, weights_only=False)
    adapted = torch.load(args.adapted, map_location="cpu", mmap=True, weights_only=False)
    a, b = base["state_dict"], adapted["state_dict"]
    if a.keys() != b.keys():
        raise ValueError("Incompatible checkpoints")
    state = {}
    for key, weight in a.items():
        other = b[key]
        if weight.shape != other.shape or weight.dtype != other.dtype:
            raise ValueError(f"Incompatible tensor {key}")
        state[key] = torch.lerp(weight, other, args.fraction) if weight.is_floating_point() else weight.clone()
    model = {key: adapted[key] for key in ("hyper_parameters", "pytorch-lightning_version")}
    model.update(state_dict=state, base=str(args.base), adapted=str(args.adapted), adapted_fraction=args.fraction)
    temp = args.output.with_suffix(".tmp")
    torch.save(model, temp)
    temp.replace(args.output)


if __name__ == "__main__":
    main()
