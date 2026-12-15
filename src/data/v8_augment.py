"""v8 channel augmentation covering Teffic-Audio (arXiv 2607.28351) and VeriSpoof-Plus (arXiv 2611.04634).

With probability ``p`` a clip gets 1..``max_ops`` distinct operations (Teffic: p=0.5, 1-2 ops), applied in a fixed
acoustic -> channel order; the same distribution for both labels, so no operation can become a class cue.

  rawboost     RawBoost algo 1 / 2 / 3 (one of them)                                   Teffic
  rir          real / simulated RIR, dry-wet 0.2-1                                      Teffic, VeriSpoof
  noise        MUSAN noise, SNR 5-30 dB                                                 Teffic, VeriSpoof
  music        MUSAN music, SNR 10-30 dB                                                Teffic, VeriSpoof
  babble       MUSAN speech, 1 talker or 3-6 talkers summed, SNR 15-30 dB               Teffic, VeriSpoof (babble)
               (from ``args.speech_bank``, an int16 .npy of MUSAN speech excerpts read with mmap; NFS reads of
               the corpus cost ~210 ms per draw and made the loader the bottleneck)
  pitch        pitch shift within +-1 semitone                                          Teffic
  drc          RMS compressor + optional tanh limiter (off unless aug_weights sets it)  ours (12-11 analysis)
  filter       Butterworth LP / HP / BP, order 2-6                                      Teffic, VeriSpoof
  time_mask    1-10% of the clip zeroed in 1-5 spans                                    Teffic
  packet_loss  20 ms packets dropped at 1-10%                                           Teffic
  codec        classic codec round trip: MP3, AAC, Vorbis, Opus, Speex, AMR (ASV5 set), or a telephony
               call (G.711, G.722, G.726, G.723.1, GSM-FR, AMR, Opus/Speex NB-WB + network)   Teffic, VeriSpoof
  adv_filter   white-box adversarial filter bank (ASVspoof5 AT attacks)                 ours (asv5 arm 2d)

Neural codecs (Encodec, DAC, Mimi, SNAC, SpeechTokenizer) come from the precomputed codec pool (``p_codec`` of
the stream); silence trim / pad, level, clipping and band limiting from ``deshortcut`` (VeriSpoof's symmetric
post-processing).
"""

from __future__ import annotations

import os
import random
from typing import Dict, List, Tuple

import librosa
import numpy as np
import scipy.signal
from scipy.ndimage import uniform_filter1d

from src.data.components import telephony_codec as telephony
from src.data.components.augwrapper import (
    _corpus_files,
    _noise_excerpt,
    adv_filter,
    process_Rawboost_feature,
    reverb_drywet_shard,
)

SR = 16000
# Vorbis is in Teffic's list but not in the ASVspoof5 codec table
_CODECS = {**telephony.ASV5_CODECS,
           "vorbis_16k": dict(sr=16000, ext="ogg", args=["-c:a", "libvorbis"], bitrates=[32000, 48000, 64000, 96000])}
# application order when two ops are drawn: sources and room first, then the channel
ORDER = ["rawboost", "adv_filter", "pitch", "rir", "noise", "music", "babble", "drc", "time_mask", "filter", "codec",
         "packet_loss"]
# off unless aug_weights enables them (keeps older recipes reproducible)
DEFAULT_OFF = ("drc",)


def _mix(x: np.ndarray, n: np.ndarray, snr_db: float) -> np.ndarray:
    px, pn = float(np.mean(x ** 2)), float(np.mean(n ** 2))
    if not (px > 0 and pn > 0 and np.isfinite(px) and np.isfinite(pn)):
        return x
    return x + n * np.sqrt(px / (pn * 10 ** (snr_db / 10)))


def _drc(x: np.ndarray, rng: random.Random) -> np.ndarray:
    """Broadcast-style dynamics processing (12-11 error analysis: v8 rejects compressed / pause-free real speech).
    RMS compressor (5-50 ms window, threshold 3-20 dB under the clip RMS + 3 dB, ratio 2-10) with level make-up,
    then in 70 % of the cases a tanh soft limiter driven 1-6 dB into its ceiling."""
    rms = float(np.sqrt(np.mean(x ** 2)))
    if not (rms > 1e-6 and np.isfinite(rms)):
        return x
    env = np.sqrt(uniform_filter1d(x.astype(np.float64) ** 2, max(1, int(SR * rng.uniform(0.005, 0.05))))) + 1e-9
    ed = 20 * np.log10(env)
    thr = 20 * np.log10(rms) + 3 - rng.uniform(3, 20)
    gain = np.where(ed > thr, (thr - ed) * (1 - 1 / rng.uniform(2, 10)), 0.0)
    y = x * 10 ** (gain / 20)
    y *= rms / (float(np.sqrt(np.mean(y ** 2))) + 1e-12)
    if rng.random() < 0.7:
        c = float(np.abs(y).max()) / 10 ** (rng.uniform(1, 6) / 20)
        y = np.tanh(y / c) * c
    return y.astype(np.float32)


class V8Augment:
    def __init__(self, args, p: float = 0.5, max_ops: int = 2, weights: Dict[str, float] = None) -> None:
        self.args, self.p, self.max_ops = args, p, max_ops
        w = {k: 0.0 if k in DEFAULT_OFF else 1.0 for k in ORDER}
        w.update({"codec": 2.0})  # codecs are the largest group in both recipes
        w.update(weights or {})
        self.ops = [k for k in ORDER if w.get(k, 0) > 0]
        self.w = [w[k] for k in self.ops]
        root = args.noise_path
        self.noise_dir, self.music_dir = os.path.join(root, "noise"), os.path.join(root, "music")
        self.speech_dir = getattr(args, "speech_path", None) or os.path.join(root, "speech")
        self.speech_bank_path, self._bank = getattr(args, "speech_bank", None), None

    def _bg(self, d: str, n: int) -> np.ndarray:
        return _noise_excerpt(random.choice(_corpus_files(d)), n, SR).astype(np.float32)

    def _speech(self, n: int, rng: random.Random) -> np.ndarray:
        if not self.speech_bank_path:
            return self._bg(self.speech_dir, n)
        if self._bank is None:  # opened lazily in each worker; pages shared through the page cache
            self._bank = np.load(self.speech_bank_path, mmap_mode="r")
        b = self._bank
        if len(b) < n:
            return np.resize(np.asarray(b, dtype=np.float32), n) / 32768.0
        s = rng.randrange(len(b) - n + 1)
        return np.asarray(b[s : s + n], dtype=np.float32) / 32768.0

    def _op(self, k: str, x: np.ndarray, rng: random.Random) -> np.ndarray:
        n = len(x)
        if k == "rawboost":
            return process_Rawboost_feature(x, SR, self.args, rng.choice((1, 2, 3)))
        if k == "adv_filter":
            return adv_filter(x, self.args, SR)
        if k == "pitch":
            return librosa.effects.pitch_shift(x, sr=SR, n_steps=rng.uniform(-1.0, 1.0), res_type="soxr_hq")
        if k == "rir":
            return reverb_drywet_shard(x, self.args, SR)
        if k == "noise":
            return _mix(x, self._bg(self.noise_dir, n), rng.uniform(5, 30))
        if k == "music":
            return _mix(x, self._bg(self.music_dir, n), rng.uniform(10, 30))
        if k == "babble":
            talkers = 1 if rng.random() < 0.5 else rng.randint(3, 6)
            b = sum(self._speech(n, rng) for _ in range(talkers))
            return _mix(x, b, rng.uniform(15, 30))
        if k == "drc":
            return _drc(x, rng)
        if k == "time_mask":
            y = x.copy()
            spans = rng.randint(1, 5)
            total = int(n * rng.uniform(0.01, 0.10))
            for _ in range(spans):
                w = max(1, total // spans)
                s = rng.randrange(max(1, n - w))
                y[s : s + w] = 0.0
            return y
        if k == "filter":
            kind, order = rng.choice(("lowpass", "highpass", "bandpass")), rng.randint(2, 6)
            if kind == "lowpass":
                wn = rng.uniform(2000, 7000)
            elif kind == "highpass":
                wn = float(np.exp(rng.uniform(np.log(100), np.log(2000))))
            else:
                wn = [rng.uniform(100, 500), rng.uniform(3000, 7000)]
            sos = scipy.signal.butter(order, wn, btype=kind, fs=SR, output="sos")
            return scipy.signal.sosfilt(sos, x).astype(np.float32)
        if k == "codec":
            if rng.random() < 0.5:
                c = rng.choice(list(_CODECS))
                return telephony.codec_roundtrip(x, SR, c, rng.choice(_CODECS[c]["bitrates"]), table=_CODECS)
            nrng = np.random.default_rng(rng.getrandbits(32))
            c = str(nrng.choice(list(telephony.CODECS)))
            y, _ = telephony.telephony_augment(x, SR, c, int(nrng.choice(telephony.CODECS[c]["bitrates"])),
                                               telephony.draw_network(nrng), nrng)
            return y
        if k == "packet_loss":
            f = SR // 50
            rate = rng.uniform(0.01, 0.10)
            m = np.random.default_rng(rng.getrandbits(32)).random(-(-n // f)) < rate
            lost = np.repeat(m, f)[:n]
            return np.where(lost, 0.0, x).astype(np.float32)
        raise KeyError(k)

    def __call__(self, x: np.ndarray, rng: random.Random) -> Tuple[np.ndarray, str]:
        if rng.random() >= self.p or len(x) < SR // 10:
            return x, "none"
        k = rng.randint(1, self.max_ops)
        chosen: List[str] = []
        while len(chosen) < k:
            o = rng.choices(self.ops, weights=self.w, k=1)[0]
            if o not in chosen:
                chosen.append(o)
        chosen.sort(key=ORDER.index)
        x = np.asarray(x, dtype=np.float32)
        for o in chosen:
            x = np.asarray(self._op(o, x, rng), dtype=np.float32)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        peak = float(np.abs(x).max()) if len(x) else 0.0
        if peak > 1.0:
            x = x / peak * 0.99
        return x, "+".join(chosen)
