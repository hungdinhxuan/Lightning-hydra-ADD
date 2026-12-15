import numpy as np
import pytest

from scripts.eval_metrics_DF import compute_eer
from src.utils.eer import eer, macro_eer


@pytest.mark.parametrize("seed", range(5))
def test_eer_matches_repo_reference(seed):
    rng = np.random.default_rng(seed)
    bona = rng.normal(1.0, 1.0, int(rng.integers(50, 500)))
    spoof = rng.normal(-1.0, 1.5, int(rng.integers(50, 500)))
    ref, _ = compute_eer(bona, spoof)
    assert eer(bona, spoof)[0] == pytest.approx(ref, abs=1e-9)


def test_eer_extremes():
    assert eer(np.array([2.0, 3.0]), np.array([0.0, 1.0]))[0] == 0.0
    assert eer(np.array([0.0, 1.0]), np.array([2.0, 3.0]))[0] == 1.0
    assert np.isnan(eer(np.array([]), np.array([1.0]))[0])


def test_macro_eer_averages_cells_against_pooled_opposite_class():
    rng = np.random.default_rng(0)
    # corpus A spoof perfectly separated, corpus B spoof indistinguishable from bona
    bona = rng.normal(2.0, 0.1, 200)
    spoof_a = rng.normal(-2.0, 0.1, 100)
    spoof_b = rng.normal(2.0, 0.1, 100)
    scores = np.concatenate([bona, spoof_a, spoof_b])
    labels = np.concatenate([np.ones(200), np.zeros(200)]).astype(int)
    corpora = ["bona_c"] * 200 + ["A"] * 100 + ["B"] * 100
    out = macro_eer(scores, labels, corpora, min_cell=10)
    assert out["eer/A/spoof"] == pytest.approx(0.0, abs=0.01)
    assert out["eer/B/spoof"] == pytest.approx(0.5, abs=0.1)
    assert out["eer/bona_c/bona"] == pytest.approx(eer(bona, np.concatenate([spoof_a, spoof_b]))[0])
    cells = [out["eer/A/spoof"], out["eer/B/spoof"], out["eer/bona_c/bona"]]
    assert out["macro_eer"] == pytest.approx(np.mean(cells))
    assert out["n_cells"] == 3


def test_macro_eer_skips_small_cells():
    scores = np.array([1.0] * 60 + [0.0] * 60 + [0.5] * 5)
    labels = np.array([1] * 60 + [0] * 60 + [0] * 5)
    corpora = ["a"] * 60 + ["b"] * 60 + ["tiny"] * 5
    out = macro_eer(scores, labels, corpora, min_cell=50)
    assert "eer/tiny/spoof" not in out and out["n_cells"] == 2


def test_weighted_eer_with_unit_weights_is_unchanged():
    rng = np.random.default_rng(0)
    b, s = rng.normal(1, 1, 300), rng.normal(-1, 1, 500)
    assert eer(b, s, np.ones(300), np.ones(500)) == eer(b, s)
    # integer weights == repeating samples
    w = rng.integers(1, 4, 300)
    assert eer(b, s, w_bona=w)[0] == pytest.approx(eer(np.repeat(b, w), s)[0])


def test_balanced_macro_eer_is_not_dominated_by_one_large_opposite_corpus():
    """A large spoof corpus that the model scores as bona inflates every bona cell's EER in the
    unbalanced metric (its share of the spoof pool), but counts as one cell in the balanced one."""
    rng = np.random.default_rng(1)
    bona = rng.normal(2, 0.5, 400)                  # two bona corpora, 200 each
    good_spoof = rng.normal(-2, 0.5, 200)           # small, well separated
    bad_spoof = rng.normal(1.5, 0.5, 2000)          # large, mostly confused with bona
    scores = np.concatenate([bona, good_spoof, bad_spoof])
    labels = np.concatenate([np.ones(400), np.zeros(2200)]).astype(int)
    corpora = np.array(["a"] * 200 + ["b"] * 200 + ["good"] * 200 + ["bad"] * 2000, dtype=object)
    out = macro_eer(scores, labels, corpora, min_cell=50)
    # unbalanced: the bona cells see a spoof pool that is 91 % "bad"; balanced: 50 %
    assert out["eer/a/bona"] > out["eer_bal/a/bona"]
    # spoof cells are scored against an already-balanced bona pool (two equal cells): unchanged
    assert out["eer_bal/good/spoof"] == pytest.approx(out["eer/good/spoof"])
    assert out["macro_eer_bal"] < out["macro_eer"]
    # equal-size cells: balanced == unbalanced (up to float ties at the FRR = FAR crossing)
    eq = macro_eer(scores[:800], labels[:800], corpora[:800], min_cell=50)
    assert eq["macro_eer_bal"] == pytest.approx(eq["macro_eer"], abs=1e-3)
