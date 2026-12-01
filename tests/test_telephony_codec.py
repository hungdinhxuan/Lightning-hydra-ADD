import shutil
import subprocess

import numpy as np
import pytest

from src.data.components import telephony_codec as tc

SR = 16000


def _encoders():
    if shutil.which(tc.FFMPEG) is None:
        return ""
    return subprocess.run([tc.FFMPEG, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout


ENCODER_NAME = {"g711_alaw": "pcm_alaw", "g711_ulaw": "pcm_mulaw", "g726": " g726 ", "g723_1": "g723_1",
                "amr_nb": "libopencore_amrnb", "amr_wb": "libvo_amrwbenc", "opus_nb": "libopus",
                "opus_wb": "libopus", "speex_nb": "libspeex", "speex_wb": "libspeex", "g722": " g722 "}


@pytest.fixture(scope="module")
def speechlike():
    t = np.arange(int(1.5 * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 3 * t))).astype(np.float32)


@pytest.mark.parametrize("codec", list(tc.CODECS))
def test_roundtrip_keeps_length(codec, speechlike):
    if tc.CODECS[codec].get("tool") == "sox":
        if shutil.which(tc.SOX) is None:
            pytest.skip("sox missing")
    elif ENCODER_NAME[codec] not in _encoders():
        pytest.skip(f"ffmpeg lacks encoder for {codec}")
    for br in (tc.CODECS[codec]["bitrates"][0], tc.CODECS[codec]["bitrates"][-1]):
        y = tc.codec_roundtrip(speechlike, SR, codec, br)
        assert y.shape == speechlike.shape
        assert np.sqrt(np.mean(y ** 2)) > 0.3 * np.sqrt(np.mean(speechlike ** 2))


@pytest.mark.parametrize("model", tc.LOSS_MODELS)
def test_network_loss_rate_and_determinism(model):
    y = np.ones(SR * 60, dtype=np.float32)
    a, ia = tc.simulate_network(y, SR, 20, 0.05, model, "zero", 0, np.random.default_rng(1))
    b, ib = tc.simulate_network(y, SR, 20, 0.05, model, "zero", 0, np.random.default_rng(1))
    assert np.array_equal(a, b) and ia == ib
    assert 0.03 < ia["effective_loss_rate"] < 0.07
    assert abs(float((a == 0).mean()) - ia["effective_loss_rate"]) < 1e-3


def test_repeat_fade_conceals_with_previous_packet():
    y = np.arange(SR, dtype=np.float32)
    out, info = tc.simulate_network(y, SR, 20, 0.2, "bernoulli", "repeat_fade", 0, np.random.default_rng(0))
    plen = SR // 50
    lost = [i for i in range(1, info["n_packets"]) if not np.array_equal(out[i * plen:(i + 1) * plen], y[i * plen:(i + 1) * plen])]
    assert lost and info["n_lost_random"] >= len(lost)
    i = next(i for i in lost if i - 1 not in lost)
    assert np.allclose(out[i * plen:(i + 1) * plen], y[(i - 1) * plen:i * plen] * tc.PLC_FADE_PER_PACKET)


def test_jitter_only_drops_late_packets():
    y = np.ones(SR * 30, dtype=np.float32)
    _, info = tc.simulate_network(y, SR, 20, 0.0, "none", "zero", 40, np.random.default_rng(0))
    assert info["n_lost_random"] == 0 and 0.02 < info["effective_loss_rate"] < 0.08  # P(|N(0,40)|>80) = 4.6%


def test_condition_id():
    clean = dict(packet_loss_rate=0.0, loss_model="none", plc_mode="none", jitter_ms=0)
    lossy = dict(packet_loss_rate=0.05, loss_model="gilbert_elliott", plc_mode="zero", jitter_ms=20)
    assert tc.condition_id("amr_wb", 12650, clean) == "amr_wb_12650_net_none"
    assert tc.condition_id("amr_wb", 12650, lossy) == "amr_wb_12650_gilbert_elliott_pl05_j20_zero"


def _fake_run(codes):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, codes[len(calls) - 1], b"", b"boom")
    return run, calls


def test_run_retries_a_signal_crash(monkeypatch):
    run, calls = _fake_run([-11, 0])
    monkeypatch.setattr(tc.subprocess, "run", run)
    tc._run(["ffmpeg"])
    assert len(calls) == 2


def test_run_raises_after_repeated_signal_crashes(monkeypatch):
    run, calls = _fake_run([-11] * (tc.SIGNAL_RETRIES + 1))
    monkeypatch.setattr(tc.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="-11"):
        tc._run(["ffmpeg"])
    assert len(calls) == tc.SIGNAL_RETRIES + 1


def test_run_does_not_retry_an_ordinary_error(monkeypatch):
    run, calls = _fake_run([1, 0])
    monkeypatch.setattr(tc.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="failed \\(1\\)"):
        tc._run(["ffmpeg"])
    assert len(calls) == 1


@pytest.mark.parametrize("codec", sorted(tc.ASV5_CODECS))
def test_asv5_codec_roundtrip_keeps_length(codec, speechlike):
    enc = tc.ASV5_CODECS[codec]["args"][1]
    if enc not in _encoders():
        pytest.skip(f"ffmpeg lacks {enc}")
    for br in (tc.ASV5_CODECS[codec]["bitrates"][0], tc.ASV5_CODECS[codec]["bitrates"][-1]):
        y = tc.codec_roundtrip(speechlike, SR, codec, br, table=tc.ASV5_CODECS)
        assert y.shape == speechlike.shape
        assert np.isfinite(y).all() and np.abs(y).max() > 0.01
