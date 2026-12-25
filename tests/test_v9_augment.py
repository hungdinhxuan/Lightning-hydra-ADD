"""v9 additions to V8Augment: echo, stretch, coloured noise, env-noise list, domain-balanced draw."""
import random
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from src.data import v8_augment as va
from src.data.v8_augment import V8Augment

SR = 16000


def _speech(n=SR * 3, seed=0):
    r = np.random.default_rng(seed)
    t = np.arange(n) / SR
    return (0.3 * np.sin(2 * np.pi * 220 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t)) + 0.01 * r.standard_normal(n)
            ).astype(np.float32)


def _snr(clean, noisy):
    n = noisy - clean
    return 10 * np.log10(np.mean(clean ** 2) / np.mean(n ** 2))


@pytest.fixture
def env_list(tmp_path):
    f = tmp_path / "n.wav"
    sf.write(f, np.random.default_rng(1).standard_normal(SR * 4).astype(np.float32) * 0.1, SR)
    lst = tmp_path / "env.txt"
    lst.write_text(str(f) + "\n")
    return str(lst)


def _aug(env_list, **kw):
    args = SimpleNamespace(noise_path="/nonexistent", v9_domains=True, env_noise_list=env_list, **kw)
    w = {k: 0.0 for k in va.ORDER}
    w.update(dict(echo=1, stretch=1, envnoise=1, cnoise=1, pitch=1, drc=1, filter=1))
    return V8Augment(args, p=1.0, max_ops=2, weights=w)


def test_v8_defaults_keep_new_ops_off():
    a = V8Augment(SimpleNamespace(noise_path="/x"), p=0.5, max_ops=2)
    for k in ("stretch", "echo", "envnoise", "cnoise", "drc"):
        assert k not in a.ops
    assert not a.domain_balanced


def test_echo_adds_delayed_copy_and_keeps_length():
    x = np.zeros(SR, np.float32)
    x[100] = 0.5
    y = va._echo(x, random.Random(3))
    assert len(y) == len(x)
    taps = np.nonzero(np.abs(y) > 1e-6)[0]
    assert taps[0] == 100 and len(taps) >= 2
    d = taps[1] - 100
    assert int(0.02 * SR) <= d <= int(0.25 * SR)
    assert 0.2 * 0.5 - 1e-6 <= y[taps[1]] <= 0.6 * 0.5 + 1e-6


def test_stretch_never_longer(env_list):
    a = _aug(env_list)
    x = _speech()
    for s in range(10):
        assert len(a._op("stretch", x, random.Random(s))) <= len(x)


def test_cnoise_snr_in_range(env_list):
    a = _aug(env_list)
    x = _speech()
    for s in range(10):
        assert 14.5 <= _snr(x, a._op("cnoise", x, random.Random(s))) <= 40.5


def test_envnoise_triangular_snr(env_list):
    a = _aug(env_list, noise_snr=(5.0, 30.0), noise_snr_mode=18.0)
    x = _speech()
    v = [_snr(x, a._op("envnoise", x, random.Random(s))) for s in range(40)]
    assert min(v) >= 4.5 and max(v) <= 30.5
    assert 12 < np.median(v) < 24


def test_domain_balanced_draw_uses_distinct_domains(env_list):
    a = _aug(env_list)
    dom = {o: d for d, ops in va.DOMAINS.items() for o in ops}
    seen = set()
    for s in range(200):
        y, tag = a(_speech(SR), random.Random(s))
        ops = tag.split("+")
        assert len({dom[o] for o in ops}) == len(ops)  # never two ops of the same domain
        assert np.isfinite(y).all() and np.abs(y).max() <= 1.0
        seen.update(ops)
    assert {"echo", "stretch", "envnoise", "cnoise"} <= seen
