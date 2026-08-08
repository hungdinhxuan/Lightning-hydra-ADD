"""Channel augmentation: dry/wet reverb and random-offset background noise.

These cover the two properties the augmentors are supposed to have and the
backward compatibility that lets an earlier checkpoint still be reproduced:

* reverb without `min_wet`/`max_wet` is the old fully wet convolution, sample
  for sample;
* blending dry signal back in raises the direct-to-reverberant ratio, which is
  the whole point -- the RIR corpus is far-field only;
* noise excerpts come from the opening of the file by default and from anywhere
  in it when asked, and short files are tiled rather than leaving the tail of
  the speech unmixed.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import librosa
import scipy.signal as ss
import soundfile as sf
from pydub import AudioSegment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.components.audio_augmentor.background_noise import (  # noqa: E402
    BackgroundNoiseAugmentor,
)
from src.data.components.audio_augmentor.reverb import ReverbAugmentor  # noqa: E402
from src.data.components.audio_augmentor.utils import (  # noqa: E402
    librosa_to_pydub,
    pydub_to_librosa,
)

SR = 16000
ONSET = 160  # 10 ms of pre-delay, mid-range for the hifi_harp corpus


def far_field_rir(length: int = 8000, decay: float = 4.0) -> np.ndarray:
    """A synthetic RIR whose tail carries more energy than its direct path.

    The tail amplitude is set so the direct-to-reverberant ratio lands near
    -1 dB, which is where the hifi_harp corpus actually sits (median -0.5 dB).
    """
    rng = np.random.default_rng(0)
    rir = np.zeros(length, dtype=np.float32)
    rir[ONSET] = 1.0
    tail = np.arange(length - ONSET - 1)
    rir[ONSET + 1:] = 0.025 * rng.normal(0, 1, len(tail)) * np.exp(-decay * tail / SR)
    return rir


def burst_signal(burst_ms: int = 100, total_ms: int = 500) -> np.ndarray:
    """A tone burst followed by silence, so late energy is measurable."""
    burst = int(SR * burst_ms / 1000)
    total = int(SR * total_ms / 1000)
    data = np.zeros(total, dtype=np.float32)
    t = np.arange(burst) / SR
    data[:burst] = 0.5 * np.sin(2 * np.pi * 440 * t)
    return data


def drr_db(impulse_response: np.ndarray, window_ms: float = 2.5) -> float:
    """Direct-to-reverberant ratio, the same measure taken on the real corpus.

    Energy within +-`window_ms` of the direct-path peak against everything
    outside it.
    """
    peak = int(np.argmax(np.abs(impulse_response)))
    half = int(SR * window_ms / 1000)
    lo, hi = max(0, peak - half), peak + half
    direct = float(np.sum(np.square(impulse_response[lo:hi])))
    late = float(np.sum(np.square(impulse_response[:lo])) +
                 np.sum(np.square(impulse_response[hi:])))
    return 10 * np.log10((direct + 1e-20) / (late + 1e-20))


def effective_impulse_response(aug, rir: np.ndarray, wet_share: float) -> np.ndarray:
    """The mix is linear, so feeding it an impulse exposes what it does."""
    impulse = np.zeros(len(rir), dtype=np.float32)
    impulse[0] = 1.0
    return aug.mix_dry_wet(impulse, rir, wet_share)


@pytest.fixture
def rir_dir(tmp_path):
    path = tmp_path / "rir"
    path.mkdir()
    sf.write(path / "room.wav", far_field_rir(), SR)
    return path


@pytest.fixture
def out_dir(tmp_path):
    path = tmp_path / "out"
    path.mkdir()
    return path


def make_reverb(rir_dir, out_dir, **extra) -> ReverbAugmentor:
    config = {
        "aug_type": "reverb",
        "output_path": str(out_dir),
        "out_format": "wav",
        "rir_path": str(rir_dir),
    }
    config.update(extra)
    return ReverbAugmentor(config)


def test_default_reverb_is_the_legacy_full_convolution(rir_dir, out_dir, tmp_path):
    clip = tmp_path / "clip.wav"
    data = burst_signal()
    sf.write(clip, data, SR)

    aug = make_reverb(rir_dir, out_dir)
    aug.load(str(clip))
    aug.transform()

    # Read both sides back off disk: sf.write stores .wav as PCM_16 by default,
    # so the in-memory arrays are not what the augmentor loaded.
    loaded, _ = librosa.load(str(clip), sr=SR)
    rir_on_disk, _ = librosa.load(str(rir_dir / "room.wav"), sr=SR, mono=False)
    expected = ss.fftconvolve(loaded, rir_on_disk)
    expected = expected * (np.max(np.abs(loaded)) / np.max(np.abs(expected)))

    got = pydub_to_librosa(aug.augmented_audio)
    assert len(got) == len(expected)
    assert np.allclose(got, pydub_to_librosa(librosa_to_pydub(expected, sr=SR)))


def test_mix_trims_the_convolution_tail_to_the_input_length(rir_dir, out_dir):
    aug = make_reverb(rir_dir, out_dir, min_wet=0.5, max_wet=0.5)
    dry = burst_signal()
    mixed = aug.mix_dry_wet(dry, far_field_rir(), 0.5)
    assert len(mixed) == len(dry)


def test_zero_wet_share_returns_the_dry_signal(rir_dir, out_dir):
    aug = make_reverb(rir_dir, out_dir, min_wet=0.0, max_wet=1.0)
    dry = burst_signal()
    assert np.allclose(aug.mix_dry_wet(dry, far_field_rir(), 0.0), dry)


def test_less_wet_means_a_higher_direct_to_reverberant_ratio(rir_dir, out_dir):
    """The realism claim: this corpus is far-field, mixing dry back in is what
    covers near-field capture."""
    aug = make_reverb(rir_dir, out_dir, min_wet=0.2, max_wet=1.0)
    rir = far_field_rir()

    ratios = [drr_db(effective_impulse_response(aug, rir, w)) for w in (1.0, 0.6, 0.2)]
    assert ratios[0] < ratios[1] < ratios[2]
    # The fully wet end really is far-field: no more direct than reverberant.
    assert ratios[0] < 1.0
    # The dry end reaches the near-field range a phone in the hand produces.
    assert ratios[2] > 5.0


def test_wet_range_is_validated(rir_dir, out_dir):
    with pytest.raises(ValueError, match="0 <= min <= max <= 1"):
        make_reverb(rir_dir, out_dir, min_wet=0.8, max_wet=0.2)
    with pytest.raises(ValueError, match="0 <= min <= max <= 1"):
        make_reverb(rir_dir, out_dir, min_wet=-0.1, max_wet=1.0)


@pytest.fixture
def noise_dir(tmp_path):
    path = tmp_path / "noise"
    path.mkdir()
    # A ramp, so any excerpt identifies the offset it was taken from.
    sf.write(path / "long.wav", np.linspace(-0.5, 0.5, SR * 10, dtype=np.float32), SR)
    return path


def make_noise_aug(noise_dir, out_dir, **extra) -> BackgroundNoiseAugmentor:
    config = {
        "aug_type": "background_noise",
        "output_path": str(out_dir),
        "out_format": "wav",
        "noise_path": str(noise_dir),
        "min_SNR_dB": 5,
        "max_SNR_dB": 15,
    }
    config.update(extra)
    return BackgroundNoiseAugmentor(config)


def segment(data: np.ndarray) -> AudioSegment:
    samples = np.array(data * (1 << 15), dtype=np.int16)
    return AudioSegment(samples.tobytes(), frame_rate=SR, sample_width=2, channels=1)


def test_default_excerpt_is_the_opening_slice(noise_dir, out_dir):
    aug = make_noise_aug(noise_dir, out_dir)
    noise = segment(np.linspace(-0.5, 0.5, SR * 10, dtype=np.float32))
    excerpts = {bytes(aug.excerpt(noise, 500).raw_data) for _ in range(20)}
    assert len(excerpts) == 1
    assert excerpts.pop() == bytes(noise[:500].raw_data)


def test_random_offset_walks_the_file(noise_dir, out_dir):
    aug = make_noise_aug(noise_dir, out_dir, random_offset=True)
    noise = segment(np.linspace(-0.5, 0.5, SR * 10, dtype=np.float32))
    excerpts = {bytes(aug.excerpt(noise, 500).raw_data) for _ in range(20)}
    assert len(excerpts) > 1
    for raw in excerpts:
        assert len(raw) == len(bytes(noise[:500].raw_data))


def test_short_noise_is_tiled_to_cover_the_clip(noise_dir, out_dir):
    aug = make_noise_aug(noise_dir, out_dir, random_offset=True)
    short = segment(np.linspace(-0.5, 0.5, int(SR * 0.2), dtype=np.float32))
    assert len(aug.excerpt(short, 1000)) == 1000


def test_tiling_survives_a_length_that_rounds_up(noise_dir, out_dir):
    """pydub's __len__ rounds to the nearest millisecond.

    A segment of 999.5 ms reports 1000, so tiling by ceil(target / reported)
    lands short of the target and the offset draw gets an empty range.
    """
    aug = make_noise_aug(noise_dir, out_dir, random_offset=True)
    rounds_up = segment(np.linspace(-0.5, 0.5, int(SR * 0.9995), dtype=np.float32))
    assert len(rounds_up) == 1000  # reported, not actual
    assert len(aug.excerpt(rounds_up, 4000)) == 4000


def test_the_default_path_does_not_tile(noise_dir, out_dir):
    """Tiling a short file raises the achieved SNR, so it has to stay opt-in:
    `background_noise_5_15` must still reproduce the checkpoints trained with
    it, and 15% of the MUSAN farm is shorter than one clip."""
    aug = make_noise_aug(noise_dir, out_dir)
    short = segment(np.linspace(-0.5, 0.5, int(SR * 0.2), dtype=np.float32))
    assert len(aug.excerpt(short, 1000)) == 200


def test_noise_mix_stays_at_the_clip_length(noise_dir, out_dir, tmp_path):
    clip = tmp_path / "clip.wav"
    sf.write(clip, burst_signal(total_ms=1000), SR)

    aug = make_noise_aug(noise_dir, out_dir, random_offset=True)
    aug.load(str(clip))
    aug.transform()
    assert len(aug.augmented_audio) == 1000
