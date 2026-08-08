"""Sampling weights for the training augmentation draw.

Kept separate from the datamodules so it can be tested without importing torch,
fairseq, or librosa.
"""

from __future__ import annotations

import itertools


def resolve_aug_weights(args, augmentation_methods) -> list[float] | None:
    """Cumulative sampling weights for `augmentation_methods`, or None.

    None means "draw uniformly", which is what every config written before this
    option did and must keep doing.

    Weights need not sum to 1; they are normalised here, so a config can use
    whole numbers. The return value is cumulative so callers can hand it
    straight to `random.choices(cum_weights=...)` without re-accumulating on
    every sample.
    """
    if args is None:
        return None
    weights = args.get("augmentation_weights", None)
    if not weights:
        return None

    weights = [float(w) for w in weights]
    if len(weights) != len(augmentation_methods):
        raise ValueError(
            f"augmentation_weights has {len(weights)} entries but "
            f"augmentation_methods has {len(augmentation_methods)}; "
            "they are positional, so they must line up"
        )
    if any(w < 0 for w in weights):
        raise ValueError(f"augmentation_weights must be non-negative, got {weights}")

    total = sum(weights)
    if total <= 0:
        raise ValueError(
            f"augmentation_weights must sum to more than zero, got {weights}"
        )

    return list(itertools.accumulate(w / total for w in weights))
