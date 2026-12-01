"""Telephony-like channel simulation: band limit -> real codec round trip -> packet loss / jitter / PLC.

Self-contained (numpy, scipy, soundfile + ffmpeg/sox binaries) so the same code drives online
training augmentation (augwrapper.telephony_codec) and offline dataset generation
(scripts/kipot/codec_aug_from_csv.py).

Codec round trips go through real encoders. Packet loss is applied to the decoded signal on
packet boundaries and concealed in the PCM domain; decoder-internal PLC and the state mismatch a
lost frame causes inside the decoder are not modelled.
"""
import json
import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

FFMPEG = os.environ.get("TELEPHONY_FFMPEG", "ffmpeg")
SOX = os.environ.get("TELEPHONY_SOX", "sox")

# family: nb = 8 kHz narrowband channel (300-3400 Hz), wb = 16 kHz wideband channel (50-7000 Hz)
CODECS = {
    "g711_alaw": dict(family="nb", sr=8000, packet_ms=20, bitrates=[64000], ext="wav",
                      args=["-c:a", "pcm_alaw"], params=dict(standard="ITU-T G.711 A-law")),
    "g711_ulaw": dict(family="nb", sr=8000, packet_ms=20, bitrates=[64000], ext="wav",
                      args=["-c:a", "pcm_mulaw"], params=dict(standard="ITU-T G.711 mu-law")),
    "g726": dict(family="nb", sr=8000, packet_ms=20, bitrates=[16000, 24000, 32000, 40000], ext="wav",
                 args=["-c:a", "g726"], params=dict(standard="ITU-T G.726 ADPCM")),
    "g723_1": dict(family="nb", sr=8000, packet_ms=30, bitrates=[6300], ext="tco",
                   args=["-c:a", "g723_1"], params=dict(standard="ITU-T G.723.1 MP-MLQ")),
    "gsm_fr": dict(family="nb", sr=8000, packet_ms=20, bitrates=[13000], ext="gsm", tool="sox",
                   args=[], params=dict(standard="ETSI GSM 06.10 full rate")),
    "amr_nb": dict(family="nb", sr=8000, packet_ms=20,
                   bitrates=[4750, 5150, 5900, 6700, 7400, 7950, 10200, 12200], ext="amr",
                   args=["-c:a", "libopencore_amrnb"], params=dict(standard="3GPP AMR-NB", dtx=0)),
    "opus_nb": dict(family="nb", sr=8000, packet_ms=20, bitrates=[6000, 8000, 12000], ext="ogg",
                    args=["-c:a", "libopus", "-application", "voip", "-frame_duration", "20", "-vbr", "on"],
                    params=dict(standard="IETF RFC 6716 Opus", application="voip", bandwidth="narrowband",
                                frame_duration_ms=20, vbr="on")),
    "speex_nb": dict(family="nb", sr=8000, packet_ms=20, bitrates=[8000, 11000, 15000], ext="spx",
                     args=["-c:a", "libspeex"], params=dict(standard="Speex narrowband", vbr=0)),
    "g722": dict(family="wb", sr=16000, packet_ms=20, bitrates=[64000], ext="wav",
                 args=["-c:a", "g722"], params=dict(standard="ITU-T G.722 SB-ADPCM")),
    "amr_wb": dict(family="wb", sr=16000, packet_ms=20,
                   bitrates=[6600, 8850, 12650, 14250, 15850, 18250, 19850, 23050, 23850], ext="amr",
                   args=["-c:a", "libvo_amrwbenc"], params=dict(standard="3GPP AMR-WB (G.722.2)", dtx=0)),
    "opus_wb": dict(family="wb", sr=16000, packet_ms=20, bitrates=[16000, 24000, 32000], ext="ogg",
                    args=["-c:a", "libopus", "-application", "voip", "-frame_duration", "20", "-vbr", "on"],
                    params=dict(standard="IETF RFC 6716 Opus", application="voip", bandwidth="wideband",
                                frame_duration_ms=20, vbr="on")),
    "speex_wb": dict(family="wb", sr=16000, packet_ms=20, bitrates=[16800, 23800], ext="spx",
                     args=["-c:a", "libspeex"], params=dict(standard="Speex wideband", vbr=0)),
}

# Plain compression round trips covering ASVspoof5's Track 1 eval codecs (paper Table 3) except the
# neural ones (C04 Encodec, C07 mp3+Encodec) and C11 (unspecified). No band-pass, no network: the
# eval set applies the codec alone. Bitrates span each codec's eval range.
ASV5_CODECS = {
    "opus_16k": dict(sr=16000, ext="ogg", args=["-c:a", "libopus"],
                     bitrates=[6000, 8000, 12000, 16000, 20000, 24000, 30000]),             # C01
    "amr_wb": dict(sr=16000, ext="amr", args=["-c:a", "libvo_amrwbenc"],
                   bitrates=[6600, 8850, 12650, 14250, 15850, 18250, 19850, 23050]),       # C02
    "speex_16k": dict(sr=16000, ext="spx", args=["-c:a", "libspeex"],
                      bitrates=[5750, 7750, 9800, 12800, 16800, 20600, 23800, 27800, 34200]),  # C03
    "mp3_16k": dict(sr=16000, ext="mp3", args=["-c:a", "libmp3lame"],
                    bitrates=[48000, 64000, 96000, 128000, 160000]),                       # C05
    "m4a_16k": dict(sr=16000, ext="m4a", args=["-c:a", "aac"],
                    bitrates=[16000, 32000, 64000, 96000, 128000]),                        # C06
    "opus_8k": dict(sr=8000, ext="ogg", args=["-c:a", "libopus"],
                    bitrates=[4000, 6000, 8000, 12000, 16000, 20000]),                     # C08
    "amr_nb": dict(sr=8000, ext="amr", args=["-c:a", "libopencore_amrnb"],
                   bitrates=[4750, 5150, 5900, 6700, 7400, 7950, 10200, 12200]),           # C09
    "speex_8k": dict(sr=8000, ext="spx", args=["-c:a", "libspeex"],
                     bitrates=[3950, 5950, 8000, 11000, 15000, 18200, 24600]),             # C10
}

BANDS = {"nb": (300.0, 3400.0), "wb": (50.0, 7000.0)}
LOSS_MODELS = ("bernoulli", "gilbert_elliott")
PLC_MODES = ("zero", "repeat_fade")
JITTER_BUFFER_MS = 80.0
GE_MEAN_BURST_PACKETS = 2.0
PLC_FADE_PER_PACKET = 0.5


SIGNAL_RETRIES = 2


def _run(cmd):
    # The static ffmpeg build occasionally dies on a signal (SIGSEGV) on input it handles fine
    # when rerun; one such crash in a DataLoader worker ended a training run. Rerun those;
    # an ordinary non-zero exit is a real error and raises at once.
    for _ in range(SIGNAL_RETRIES + 1):
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if r.returncode >= 0:
            break
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({r.returncode}): {r.stderr.decode(errors='replace')[-400:]}")


def bandpass(x, sr, family):
    lo, hi = BANDS[family]
    sos = butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return sosfilt(sos, x).astype(np.float32)


def codec_roundtrip(x, sr, codec, bitrate, table=CODECS):
    """Encode x (mono float, sr Hz) with the real codec at codec sample rate, decode back to sr, same length."""
    c = table[codec]
    with tempfile.TemporaryDirectory(prefix="telco_") as d:
        src, enc, dec = f"{d}/in.wav", f"{d}/enc.{c['ext']}", f"{d}/dec.wav"
        sf.write(src, np.clip(x, -1.0, 1.0), sr, subtype="PCM_16")
        if c.get("tool") == "sox":
            _run([SOX, "-q", src, "-r", str(c["sr"]), "-c", "1", enc])
            _run([SOX, "-q", enc, "-r", str(sr), "-b", "16", dec])
        else:
            br = [] if bitrate == 64000 else ["-b:a", str(bitrate)]  # G.711/G.722 are fixed-rate
            _run([FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", src,
                  "-ac", "1", "-ar", str(c["sr"]), *c["args"], *br, enc])
            _run([FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", enc,
                  "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", dec])
        y, ysr = sf.read(dec, dtype="float32", always_2d=True)
    assert ysr == sr, (ysr, sr)
    y = y.mean(axis=1)
    return np.pad(y, (0, max(0, len(x) - len(y))))[:len(x)]


def _loss_mask(n, loss_rate, loss_model, rng):
    if loss_model == "bernoulli":
        return rng.random(n) < loss_rate, {}
    # Simple Gilbert model: Bad state always loses, Good never; mean burst = 1/r packets.
    r = 1.0 / GE_MEAN_BURST_PACKETS
    p = loss_rate * r / (1.0 - loss_rate)
    lost, bad = np.zeros(n, dtype=bool), rng.random() < loss_rate
    for i in range(n):
        lost[i] = bad
        bad = (rng.random() >= r) if bad else (rng.random() < p)
    return lost, {"ge_p_good_to_bad": round(p, 6), "ge_r_bad_to_good": r}


def simulate_network(y, sr, packet_ms, loss_rate, loss_model, plc_mode, jitter_ms, rng):
    """Drop packets (random loss + packets later than the jitter buffer) and conceal them."""
    plen = int(sr * packet_ms / 1000)
    n = int(np.ceil(len(y) / plen))
    lost, extra = (_loss_mask(n, loss_rate, loss_model, rng) if loss_rate > 0
                   else (np.zeros(n, dtype=bool), {}))
    late = (np.abs(rng.normal(0.0, jitter_ms, n)) > JITTER_BUFFER_MS) if jitter_ms > 0 else np.zeros(n, dtype=bool)
    drop = lost | late
    out, last, run = y.copy(), np.zeros(plen, dtype=np.float32), 0
    for i in range(n):
        s, e = i * plen, min((i + 1) * plen, len(y))
        if not drop[i]:
            last, run = y[s:e] if e - s == plen else np.pad(y[s:e], (0, plen - (e - s))), 0
            continue
        run += 1
        out[s:e] = 0.0 if plc_mode == "zero" else (last * PLC_FADE_PER_PACKET ** run)[:e - s]
    info = dict(n_packets=int(n), n_lost_random=int(lost.sum()), n_late_jitter=int((late & ~lost).sum()),
                effective_loss_rate=round(float(drop.mean()) if n else 0.0, 6),
                jitter_buffer_ms=JITTER_BUFFER_MS, packet_ms=packet_ms, **extra)
    return out, info


def telephony_augment(x, sr, codec, bitrate, network, rng):
    """x: mono float at sr. network: dict(packet_loss_rate, loss_model, plc_mode, jitter_ms).
    Returns (y, meta) with y the same length as x."""
    c = CODECS[codec]
    lo, hi = BANDS[c["family"]]
    y = codec_roundtrip(bandpass(x, sr, c["family"]), sr, codec, bitrate)
    steps = [f"bandpass_{int(lo)}_{int(hi)}hz_butter4", f"resample_{sr}_to_{c['sr']}",
             f"encode_decode_{codec}_{bitrate}bps", f"resample_{c['sr']}_to_{sr}"]
    net_info = {}
    if network["packet_loss_rate"] > 0 or network["jitter_ms"] > 0:
        y, net_info = simulate_network(y, sr, c["packet_ms"], network["packet_loss_rate"], network["loss_model"],
                                       network["plc_mode"], network["jitter_ms"], rng)
        steps.append(f"packet_loss_{network['loss_model']}_{network['packet_loss_rate']}"
                     f"_jitter_{network['jitter_ms']}ms_plc_{network['plc_mode']}")
    params = dict(c["params"], tool=c.get("tool", "ffmpeg"), encoder_args=c["args"], container=c["ext"],
                  family=c["family"], band_hz=[lo, hi], packet_ms=c["packet_ms"])
    return y, dict(codec_parameters=params, augmentation_steps=steps, network_info=net_info)


def draw_network(rng, p_impaired=0.5):
    if rng.random() >= p_impaired:
        return dict(packet_loss_rate=0.0, loss_model="none", plc_mode="none", jitter_ms=0)
    return dict(packet_loss_rate=float(rng.choice([0.01, 0.02, 0.05, 0.10])),
                loss_model=str(rng.choice(LOSS_MODELS)),
                plc_mode=str(rng.choice(PLC_MODES, p=[0.3, 0.7])),
                jitter_ms=int(rng.choice([0, 10, 20, 40])))


def condition_id(codec, bitrate, network):
    base = f"{codec}_{bitrate}"
    if network["loss_model"] == "none":
        return base + "_net_none"
    return (f"{base}_{network['loss_model']}_pl{int(round(network['packet_loss_rate'] * 100)):02d}"
            f"_j{network['jitter_ms']}_{network['plc_mode']}")


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
