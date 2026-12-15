# v8: GigaAM-Multilingual-v2 frontend, recipe and dataset (plan 2026-12-07)

Priority (user): try GigaAM-Multilingual-v2 first. Constraints: Arena (no public dev/eval) + SpoofRadar (no eval-set use, incl. performance feedback), closed-source submission, TRT FP16 10 s inference.

## 1. Frontend facts (verified from HF `ai-sage/GigaAM-Multilingual-v2@ssl` config + github code)
- Encoder: `ZapformerEncoder` (Zipformer-like, 3 stages). Layers 7/12/6 = 25. Dims 1024/1280/1024, heads 16/20/16. Downsampling 1,2,1, so the middle stage runs at half the frame rate. Conv frontend channels 16/64/128, `causal_frontend: true`.
- Modes: `dual_mode`. Streaming chunk sizes {-1, 4, 8, 16}; window [-1,-1] is full context. **Use full context.**
- Input: log-mel with 64 bins, HTK scale, 0–8 kHz, n_fft = win = 320 (20 ms), hop 160 (10 ms), center=False, 16 kHz.
- Output frame rate: ~25 Hz, and ~12.5 Hz in the middle stage.
- Weights: 1.53 GB fp32, about **382M params** (the model card's 776M includes ASR heads). `encoder_autocast_dtype: float32` by default.
- Padding: supported (`lengths`, `pad_mask`, masked time in subsampling). Flash-attn varlen is optional; check the SDPA fallback.
- Dependencies: the official package needs torchaudio (MelSpectrogram) + `transformers<5`; HF loading needs `trust_remote_code`. **Plan:** vendor `modeling_gigaam.py` (MIT) into `src/models/components/gigaam/`, reimplement the mel transform with `torch.stft` + an HTK filterbank (no torchaudio, ONNX-friendly), and verify parity with the official package in a separate venv.

## 2. Model architecture (v8-G)
```
wav 16k [B,T] + lengths
 → LogMel64 (torch.stft, in-model, fp32)          # same graph in TRT
 → GigaAM Zapformer encoder, full context, full FT
 → layer taps: 25 hidden states
      mid-stage (1280-d, 12.5 Hz) → repeat×2 to 25 Hz → Linear 1280→1024
      LayerNorm each → softmax layer weights (learned)   # = our v7 layer_mix
 → MHASP (4 heads, masked mean+std) → 2048
 → MLP 2048→1536→1024 → MLP 1024→512→2 logits       # Teffic head, 2-logit CE contract
```
- About 390M params in total. Every op is mask-aware, with full-length bucketing as in v7.
- Ablations (pilot, v8-dev only): last layer vs layer mix; MHASP vs masked TCM head.
- **Risk: 25 Hz frames, 64 mel bins, no phase.** If short-artifact detection (vocoder/codec) is weak on dev, the v8b option is a light high-resolution branch (e.g., 100 Hz LFCC/CQT CNN, ~2M params) fused before pooling.

## 3. Training recipe
- **Init and fine-tuning:** start from the SSL checkpoint. Full FT, AdamW, layer-wise LR (encoder 1e-5 → 2e-5, decayed toward the lower stages ×0.85/layer; head 5e-4). Warmup 3k, cosine. Weight decay 0.01. Grad clip 50 (v6 finding).
- **Precision:** test bf16 against the fp32 encoder default in the smoke run (loss/grad finiteness, dev parity). Fall back to an fp32 mel + fp32 first stage if needed.
- **Loss:** 2-class CE. A 2-logit softmax is equivalent to Teffic's BCE.
- **Batch:** duration buckets; ~480 audio-seconds per GPU; train crop ≤ 12 s (inference cap 10 s).
- **Sampler:** Teffic scheme. Spoof unit = generator (equal share, floor 1000); bona spread equally over corpora (≈ α→0). Pools: main / short (<2 s VAD crops) / partial (PartialSpoof train) / hard (redteam).
- **Augmentation:** Teffic suite on the fly, p=0.5, 1–2 ops, both labels.
  - Ops: RawBoost 1/2/3, RIR, MUSAN (noise 5–30, speech 15–30, music 10–30 dB), pitch ±1 st, LP 2.2–7.2k / HP 70–360 / BP 300–4k, time mask 1–10%, packet loss 1–10% (20 ms).
  - Codecs (ffmpeg): MP3, Vorbis, Opus, AAC, Speex, GSM, G.711, G.723.1. EnCodec/DAC come from a precomputed pool, because they are GPU-heavy.
  - Caveat: our run A (a codec pool in a short fine-tune) hurt DF21/ITW. Teffic (from scratch, broad suite) gained most from it. Settle this in a pilot on v8-dev.
- **Length:** pilots 20k steps. Full run ~160k steps on aisrc8 4×PRO6000 (estimate ~1.5–2 days; measure in the smoke run).
- **Selection:** v8-dev `macro_eer_bal`, `averaged_top5`, declared in advance. Internal suites (KIPoT, German2026, DSD, MLAAD v7–v10, ElevenLabs hold-out) are reported but never shown during iteration of the 16 public eval sets.

## 4. Dataset v8
Every row passes the registry gate (`/data/hungdx/v8/registry`, rules R1–R5). Generated data must also record its **reference audio** and **text** provenance, and the reference must come from a train split.

### 4.1 Public (train splits only)
v8a whitelist base (2.59M main) plus:
- Full SpoofCeleb train (~2.3M spoof), full SpeechFake BD train (629k), full Codecfake-Xie train (minus R4), SpeechFake MD train (en/zh 62.6k), ASV19 LA train (25k).
- DFADD train, WaveFake, ASV2015 train, ReplayDF train, FoR training (all versions).
- Bona: LibriSpeech train-960 (minus LibriSeVoc/SONAR chapters), GigaSpeech XL, CN-Celeb2, AISHELL-3 (minus R4), CommonVoice train.tsv (minus XMAD clips), MLS non-en.

### 4.2 Internal
- ElevenLabs Nov/Dec 2026 + older; voice-disjoint, with hold-out voices for dev.
- AIHub bona: FreeCommunication, Noisy_Env_Command, SV; plus K-SASV.
- (removed 2026-12-07: KISA_NEW20_ssr_v3_qwen3 is only 20 long recordings with unknown labels and provenance, not a Qwen3-TTS corpus)
- April synthesizers, Sora/Veo3/Seedance/WAN/KlingAI, telephony, DSD pool internal synths.

### 4.3 New TTS campaign (`/home/hungdx/code/Synthesizer`, gateway on aisrc8 Node B)
- **Engines:**
  - Qwen3-TTS (Base clone / CustomVoice / VoiceDesign), VoxCPM2, OmniVoice, MeanVC2, Ming3, Zonos3.
  - Kani-TTS / Kani-TTS2, MOSS-TTS-local, VibeVoice, Voxtral, Magpie, Mira.
  - APIs: ElevenLabs, MiniMax.
  - Vevo2 / EZ-VC have **non-commercial checkpoints**: tag them and keep them separable (D-L).
- **Languages:** en, zh, ko, ja, de, es, fr, ru, plus the MLS languages.
- **References (train splits only):** VoxCeleb2 dev (= VoxCeleb2 training partition; SpoofCeleb eval uses VoxCeleb1), LibriTTS train (minus LibriSeVoc/SONAR chapters), AISHELL-3 (minus R4), MLS train, AIHub, Speech Commands train list (ultrashort).
- **Text:** Synthesizer transcripts; drop any line that matches eval-set transcripts.
- **Matched bona:** other utterances of the same reference speakers, so speaker identity is not a shortcut.
- **Volume:** ~2–5k utts per engine × language × mode → ~250–400k.
- **Held out for dev:** 2–3 whole engines (unseen-generator dev), e.g. Kani-TTS2 and Magpie.

### 4.4 Hard-spoof pool (`/data/redteam-add-paper/redteam/artifacts`)
- FoeGlass-style corpora (qwen_tts, voxcpm2, omnivoice, ElevenLabs) selected to fool ADD detectors.
- Keep only candidates whose reference is an ASV19 LA **train** speaker (asv_attack_LA_00xx → verify against the train protocol) or another train-split source.
- **Drop VCTK-referenced runs** (D2: VCTK may be ASV19/21 eval audio).
- Dedup and register. Quota ~3–5% (hard pool).

### 4.5 v8-dev (selection)
Built from:
- speaker-held-out slices of the public train splits;
- internal hold-outs (ElevenLabs voices, AIHub speakers);
- the held-out TTS engines;
- a codec-augmented copy (fixed seed).

About 60–80k utts. Written as WebDataset shards (flac+json, `group`).

## 5. Inference / submission
- Mel stays inside the ONNX graph. TRT FP16 parity is checked against PyTorch fp32 (the encoder defaults to fp32, so keep fp32 layers if FP16 drifts).
- 10 s cap, single mode. Reviewer API = same engine + key + model hash. Score the official package once, then submit closed-source.

## 6. Order and gates
| Step | Work | Gate |
|---|---|---|
| 0 | Vendor Zapformer + torch mel; parity vs official pkg (100 clips); padding invariance; ONNX export; throughput on 5090/PRO6000 | max diff < 1e-3; padded == unpadded; ONNX/TRT OK |
| 1 | Data: ingest public + internal; registry gate; redteam filter; v8-dev shards; compliance report | every row has a rule trail |
| 2 | TTS campaign on Synthesizer (runs in parallel with 3) | provenance logged |
| 3 | Pilots 20k (v8-dev only): P1 GigaAM+MHASP vs XLS-R+TCM (v7 recipe); P2 layer mix vs last; P3 aug suite on/off; P4 bf16 vs fp32 encoder | pick by v8-dev |
| 4 | Full train (winner) on aisrc8 | — |
| 5 | Internal eval (TRT 10 s) → freeze → export → API → official scoring once → submit | go/no-go on internal only |
