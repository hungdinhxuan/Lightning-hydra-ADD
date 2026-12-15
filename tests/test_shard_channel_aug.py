"""In-memory MUSAN-noise and RIR augmentation for shard pipelines (no source file path)."""

import random
import types

import numpy as np
import pytest
import soundfile as sf
import torch

from src.data.components import augwrapper
from src.data.components.augwrapper import background_noise_0_25_shard, reverb_drywet_shard
from src.data.dataset_optimized import _make_augment_map

SR = 16000


def speech(n=SR, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    return (0.1 * np.sin(2 * np.pi * 220 * t) + 0.01 * rng.normal(size=n)).astype(np.float32)


@pytest.fixture
def noise_dir(tmp_path):
    d = tmp_path / "musan" / "noise"
    d.mkdir(parents=True)
    rng = np.random.default_rng(1)
    sf.write(d / "long.wav", (0.05 * rng.normal(size=5 * SR)).astype(np.float32), SR)
    return tmp_path / "musan"


@pytest.fixture
def rir_dir(tmp_path):
    d = tmp_path / "rirs"
    d.mkdir()
    rir = np.zeros(SR // 2, dtype=np.float32)
    rir[160] = 1.0
    tail = np.arange(len(rir) - 161)
    rir[161:] = 0.025 * np.random.default_rng(2).normal(size=len(tail)) * np.exp(-4.0 * tail / SR)
    sf.write(d / "room.wav", rir, SR)
    return d


def achieved_snr(clean, mixed):
    return 10 * np.log10(np.sum(clean ** 2) / np.sum((mixed - clean) ** 2))


def test_noise_hits_the_drawn_integer_snr_over_the_0_25_range(noise_dir):
    args = types.SimpleNamespace(noise_path=str(noise_dir))
    x = speech()
    snrs = []
    for seed in range(60):
        random.seed(seed)
        y = background_noise_0_25_shard(x, args, SR)
        assert y.shape == x.shape and y.dtype == np.float32
        snrs.append(achieved_snr(x, y))
    snrs = np.asarray(snrs)
    np.testing.assert_allclose(snrs, np.round(snrs), atol=0.05)  # integer dB, as randint draws
    assert snrs.min() >= -0.05 and snrs.max() <= 25.05
    assert snrs.max() - snrs.min() > 15  # walks the range, not one point


def test_noise_excerpt_starts_anywhere_in_the_file(noise_dir):
    args = types.SimpleNamespace(noise_path=str(noise_dir))
    x = speech()
    random.seed(0)
    residuals = [background_noise_0_25_shard(x, args, SR) - x for _ in range(5)]
    # same file, different offsets -> different excerpts (normalised to remove the SNR gain)
    unit = [r / np.linalg.norm(r) for r in residuals]
    assert max(abs(float(unit[0] @ u)) for u in unit[1:]) < 0.2


def test_short_noise_file_is_tiled_over_the_whole_utterance(tmp_path):
    d = tmp_path / "short"
    d.mkdir()
    sf.write(d / "blip.wav", (0.05 * np.random.default_rng(3).normal(size=SR // 4)).astype(np.float32), SR)
    x = speech(3 * SR)
    random.seed(1)
    residual = background_noise_0_25_shard(x, types.SimpleNamespace(noise_path=str(d)), SR) - x
    assert np.abs(residual[-SR // 2:]).max() > 0  # the tail is mixed too


def test_noise_leaves_digital_silence_untouched(noise_dir):
    x = np.zeros(SR, dtype=np.float32)
    y = background_noise_0_25_shard(x, types.SimpleNamespace(noise_path=str(noise_dir)), SR)
    np.testing.assert_array_equal(y, x)


def test_corpus_is_listed_once_per_process(noise_dir, monkeypatch):
    calls = []
    real = augwrapper.recursive_list_files
    monkeypatch.setattr(augwrapper, "recursive_list_files", lambda p: calls.append(p) or real(p))
    monkeypatch.setattr(augwrapper, "_CORPUS_FILES", {})
    args = types.SimpleNamespace(noise_path=str(noise_dir))
    for _ in range(5):
        background_noise_0_25_shard(speech(), args, SR)
    assert calls == [str(noise_dir)]


def test_missing_corpus_fails_loudly(tmp_path):
    with pytest.raises(FileNotFoundError):
        background_noise_0_25_shard(speech(), types.SimpleNamespace(noise_path=str(tmp_path / "none")), SR)


def test_reverb_keeps_length_and_peak_and_resamples_rirs(rir_dir):
    x = speech(2 * SR)
    random.seed(0)
    y = reverb_drywet_shard(x, types.SimpleNamespace(rir_path=str(rir_dir)), SR)
    assert y.shape == x.shape and y.dtype == np.float32 and np.isfinite(y).all()
    assert np.max(np.abs(y)) == pytest.approx(np.max(np.abs(x)), rel=1e-5)
    assert not np.allclose(y, x)

    # a 48 kHz, 2-channel RIR: channel 0 used, resampled to 16 kHz before convolving
    rir48, _ = sf.read(rir_dir / "room.wav")
    sf.write(rir_dir / "room48.wav", np.stack([np.repeat(rir48, 3), np.zeros(3 * len(rir48))], 1), 48000)
    rir = augwrapper._read_mono(str(rir_dir / "room48.wav"), SR, first_channel=True)
    assert abs(len(rir) - len(rir48)) <= 2 and np.any(rir)


@pytest.mark.parametrize("method", ["background_noise_0_25_shard", "reverb_drywet_shard"])
def test_shard_pipeline_runs_channel_augmentation_without_source_file(method, noise_dir, rir_dir):
    args = types.SimpleNamespace(online_aug=True, aug_dir="/nonexistent", noise_path=str(noise_dir),
                                 rir_path=str(rir_dir))
    s = {"__key__": "corpus/sub/utt_001", "wav": torch.from_numpy(speech()), "sample_rate": SR}
    out = _make_augment_map([method], args, SR)(s)
    assert out["aug"] == method
    assert out["wav"].dtype == torch.float32 and out["wav"].shape == (SR,)
    assert torch.isfinite(out["wav"]).all()
