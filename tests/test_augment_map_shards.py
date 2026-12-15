"""Augmentation inside shard pipelines: samples carry no source file path."""

import types

import pytest
import torch

from src.data.dataset_optimized import _make_augment_map

RAWBOOST_ARGS = dict(nBands=5, minF=20, maxF=8000, minBW=100, maxBW=1000, minCoeff=10, maxCoeff=100, minG=0,
                     maxG=0, minBiasLinNonLin=5, maxBiasLinNonLin=20, N_f=5, P=10, g_sd=2, SNRmin=10, SNRmax=40)


def sample(key="corpus/sub/utt_001"):
    return {"__key__": key, "wav": torch.randn(16000) * 0.05, "sample_rate": 16000}


@pytest.mark.parametrize("method", ["RawBoostdf", "RawBoost12", "none"])
def test_path_free_augmentors_run_without_source_file(method):
    args = types.SimpleNamespace(aug_dir="/nonexistent", online_aug=True, **RAWBOOST_ARGS)
    out = _make_augment_map([method], args, 16000)(sample())
    assert out["wav"].dtype == torch.float32
    assert out["wav"].shape == (16000,)
    assert torch.isfinite(out["wav"]).all()


def test_file_based_augmentor_fails_loudly_without_source_file():
    args = types.SimpleNamespace(aug_dir="/nonexistent", online_aug=True, noise_path="/nonexistent")
    with pytest.raises(Exception):
        _make_augment_map(["background_noise_5_15"], args, 16000)(sample())
