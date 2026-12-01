"""The replay dataset must honour augmentation_weights, like the normal one does.

Until this landed, ReplayDataset drew methods with random.randrange, so a config
carrying augmentation_weights trained at a uniform dose and reported the
weighted vector it never used.
"""

import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from src.data import replay_multiview_datamodule as rdm
from src.data.replay_multiview_datamodule import ReplayDataset

METHODS = ["RawBoostdf", "RawBoost12", "background_noise_0_25", "reverb_drywet", "none"]
# The Phase 4b vector: heavy methods (noise, reverb) hold 0.10 of the draw.
WEIGHTS = [0.30, 0.30, 0.05, 0.05, 0.30]


def _dataset(monkeypatch, weights):
    """A ReplayDataset with only the attributes _get_sample reads.

    __init__ builds class index pools and a Dataset_base, neither of which the
    augmentation draw touches, and both of which would need real audio.
    """
    drawn = Counter()

    monkeypatch.setattr(rdm, "load_audio", lambda *a, **k: np.zeros(64000, dtype=np.float32))
    for method in METHODS:
        monkeypatch.setitem(
            rdm.__dict__,
            method,
            lambda X, *a, _m=method, **k: (drawn.update([_m]), X)[1],
        )

    dataset = object.__new__(ReplayDataset)
    dataset.args = {"augmentation_weights": weights} if weights else {}
    dataset.augmentation_methods = METHODS
    dataset.aug_method_count = len(METHODS)
    dataset.use_augmentation = True
    dataset.aug_cum_weights = rdm.resolve_aug_weights(dataset.args, METHODS)
    dataset.sample_rate = 16000
    dataset.base_dir = "/nowhere/"
    dataset.cache_dir = None
    dataset.return_source = False
    return dataset, drawn


def test_weights_shape_the_draw(monkeypatch):
    dataset, drawn = _dataset(monkeypatch, WEIGHTS)
    random.seed(1234)

    for _ in range(20000):
        dataset._get_sample("utt", {"utt": 0})

    heavy = (drawn["background_noise_0_25"] + drawn["reverb_drywet"]) / 20000
    assert heavy == pytest.approx(0.10, abs=0.01), drawn
    assert drawn["none"] / 20000 == pytest.approx(0.30, abs=0.02), drawn


def test_no_weights_still_draws_uniformly(monkeypatch):
    """Every config written before weights existed must keep its behaviour."""
    dataset, drawn = _dataset(monkeypatch, None)
    assert dataset.aug_cum_weights is None
    random.seed(1234)

    for _ in range(20000):
        dataset._get_sample("utt", {"utt": 0})

    for method in METHODS:
        assert drawn[method] / 20000 == pytest.approx(0.20, abs=0.02), drawn
