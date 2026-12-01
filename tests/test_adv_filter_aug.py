import numpy as np
import pytest
import torch

from scripts.adv_filter_bank import AdvFilter
from src.data.components import augwrapper as aw


def _bank(tmp_path, entries):
    p = tmp_path / "bank.pt"
    torch.save(entries, p)
    aw._ADV_BANK.clear()
    return str(p)


def _filter(orders, length=33, seed=0):
    f = AdvFilter(length, orders)
    with torch.no_grad():
        f.h.add_(0.05 * torch.randn(f.h.shape, generator=torch.Generator().manual_seed(seed)))
    return f


@pytest.mark.parametrize("orders", [1, 3])
def test_numpy_filter_matches_the_torch_one_it_was_fitted_with(orders):
    f = _filter(orders)
    x = (0.1 * np.random.default_rng(0).standard_normal(4000)).astype(np.float32)
    want = f(torch.from_numpy(x)[None]).detach().numpy()[0]
    got = aw.apply_adv_filter(x, f.h.detach().numpy())
    assert got.shape == x.shape
    np.testing.assert_allclose(got, want, atol=1e-4)


def test_bank_keeps_only_filters_that_flip_spoof_and_spare_bona(tmp_path):
    h = _filter(1).h.detach()
    path = _bank(tmp_path, [dict(h=h, spoof_acc_adv=0.0, bona_acc_adv=100.0),
                            dict(h=h * 2, spoof_acc_adv=90.0, bona_acc_adv=100.0),
                            dict(h=h * 3, spoof_acc_adv=0.0, bona_acc_adv=40.0)])
    kept = aw.load_adv_bank(path)
    assert len(kept) == 1
    np.testing.assert_array_equal(kept[0], h.numpy())


def test_adv_filter_reads_the_bank_from_env(tmp_path, monkeypatch):
    path = _bank(tmp_path, [dict(h=_filter(3).h.detach(), spoof_acc_adv=0.0, bona_acc_adv=100.0)])
    monkeypatch.setenv("ADV_FILTER_BANK", path)
    x = (0.1 * np.random.default_rng(1).standard_normal(16000)).astype(np.float32)
    y = aw.adv_filter(x, object())
    assert y.shape == x.shape and y.dtype == np.float32
    assert np.isclose(np.sqrt(np.mean(y ** 2)), np.sqrt(np.mean(x ** 2)), rtol=0.05)


def test_adv_filter_methods_are_registered():
    assert {"adv_filter", "adv_filter_telephony"} <= set(aw.SUPPORTED_AUGMENTATION)


def test_asv5_codec_methods_are_registered():
    assert {"asv5_codec", "adv_filter_asv5_codec"} <= set(aw.SUPPORTED_AUGMENTATION)
