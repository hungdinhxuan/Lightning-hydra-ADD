import importlib.util
from pathlib import Path

import pytest

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "src" / "data" / "components" / "aug_sampling.py"
)
spec = importlib.util.spec_from_file_location("aug_sampling", MODULE_PATH)
aug_sampling = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(aug_sampling)

resolve_aug_weights = aug_sampling.resolve_aug_weights

METHODS = ["RawBoostdf", "RawBoost12", "background_noise_5_15", "reverb_1", "none"]


def test_absent_weights_mean_uniform():
    assert resolve_aug_weights({}, METHODS) is None


def test_none_args_mean_uniform():
    assert resolve_aug_weights(None, METHODS) is None


def test_empty_list_means_uniform():
    assert resolve_aug_weights({"augmentation_weights": []}, METHODS) is None


def test_weights_are_normalised_into_cumulative_form():
    # h = 0.10: heavy methods get h/2 each, the other three split (1-h)/3
    weights = [0.30, 0.30, 0.05, 0.05, 0.30]
    cum = resolve_aug_weights({"augmentation_weights": weights}, METHODS)
    assert cum == pytest.approx([0.30, 0.60, 0.65, 0.70, 1.00])


def test_unnormalised_weights_are_accepted():
    # integers are easier to write in a config; the total is what matters
    cum = resolve_aug_weights({"augmentation_weights": [6, 6, 1, 1, 6]}, METHODS)
    assert cum == pytest.approx([0.30, 0.60, 0.65, 0.70, 1.00])


def test_length_mismatch_is_rejected():
    with pytest.raises(ValueError, match="4 entries"):
        resolve_aug_weights({"augmentation_weights": [1, 1, 1, 1]}, METHODS)


def test_negative_weight_is_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        resolve_aug_weights({"augmentation_weights": [1, 1, -1, 1, 1]}, METHODS)


def test_all_zero_weights_is_rejected():
    with pytest.raises(ValueError, match="more than zero"):
        resolve_aug_weights({"augmentation_weights": [0, 0, 0, 0, 0]}, METHODS)


def test_zero_weight_method_is_never_drawn():
    import random

    cum = resolve_aug_weights(
        {"augmentation_weights": [0.5, 0.5, 0.0, 0.0, 0.0]}, METHODS
    )
    rng = random.Random(1234)
    drawn = {
        rng.choices(range(len(METHODS)), cum_weights=cum, k=1)[0]
        for _ in range(2000)
    }
    assert drawn == {0, 1}
