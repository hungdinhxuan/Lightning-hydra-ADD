# v8: w2v-BERT 2.0 frontend, recipe and dataset (plan 2026-12-07, supersedes v8_gigaam_plan.md as primary)

Decision (user 2026-12-07): w2v-BERT 2.0 first; GigaAM-Multilingual-v2 is deferred (see v8_gigaam_plan.md).
Constraints: Arena (no public dev/eval), SpoofRadar (no eval-set use incl. performance feedback), closed-source submission, TRT FP16 with a 10 s cap.

## 1. Frontend facts (HF `facebook/w2v-bert-2.0`, MIT)
- **Architecture:** `Wav2Vec2BertModel`, 24 Conformer layers, d=1024, 16 heads. Relative-key position embeddings (Shaw; left 64 / right 8). Depthwise conv kernel 31. About 580M params.
- **Input:** `SeamlessM4TFeatureExtractor`: Kaldi fbank with 80 mel bins at 16 kHz, 25 ms window / 10 ms hop, Povey window, preemphasis 0.97, DC removal, log with mel floor. Then **per-utterance per-bin mean/var normalisation**, then stacking ×2 (stride 2) → 160-dim at **50 Hz**. Padding value 1, attention_mask on frames.
- **Pretraining defaults to override for fine-tuning:** `layerdrop 0.1`, `mask_time_prob 0.05`. Set both to 0, as in v7 `_FINETUNE_OVERRIDES`.
- **Support:** the native transformers 5.25 class works in our env; no remote code. The feature extractor is numpy, so re-implement it in torch: mask-aware statistics (valid frames only), batched, and inside the ONNX graph.

## 2. Architecture (v8-W)
```
wav 16k [B,T] + lengths
 → TorchFbank80 (Kaldi-compatible) → masked per-utt CMVN → stack×2 → [B,F,160] @50 Hz   (fp32, in-model)
 → w2v-BERT 2.0 encoder (attention_mask), full fine-tune, layerdrop=0, no SpecAugment
 → 25 hidden states → LayerNorm each → softmax layer weights (v7 layer_mix)
 → MHASP (4 heads, masked mean+std) → 2048
 → MLP 2048→1536→1024 → MLP 1024→512→2 logits           # Teffic head; 2-logit CE contract
```
- About 590M params in total. Frame mask for the encoder, pooling and layer mix. Full-length bucketing as in v7.
- Pilot ablations (v8-dev only): last layer vs layer mix; MHASP vs masked TCM head.
- **Parity tests:** TorchFbank against the HF extractor (max abs diff on features < 1e-3); padded batch equals the unpadded single pass; ONNX/TRT export of the whole graph (fbank included).
- **Memory note:** relative-key attention builds a [T,T,d_head] distance embedding per layer. Cap the train crop at 12 s (600 frames); inference is capped at 10 s.

## 3. Training recipe
- **Optimizer:** AdamW, layer-wise LR (encoder 1e-5 top with ×0.9 decay per layer downward; fbank-proj/feature layers lowest; head 5e-4). Warmup 3k + cosine. WD 0.01, grad clip 50.
- **Precision:** bf16 autocast for the encoder, fp32 for fbank/CMVN. Verify finiteness in the smoke run.
- **Loss:** CE on 2 classes.
- **Batching:** duration buckets, ~480 audio-seconds per GPU (tune in the smoke run), crop ≤ 12 s, `torch.compile` if it is stable.
- **Sampler:** Teffic scheme (spoof unit = generator, floor 1000; bona equal per corpus; ≈ our α→0). Pools main / short / partial / hard (redteam).
- **Augmentation:** Teffic suite, p=0.5, 1–2 ops, both labels.
  - Ops: RawBoost 1/2/3, RIR, MUSAN, pitch ±1 st, LP/HP/BP, time mask 1–10%, packet loss.
  - ffmpeg codecs: MP3, Vorbis, Opus, AAC, Speex, GSM, G.711, G.723.1.
  - EnCodec/DAC from a precomputed pool.
  - Checked in pilot P3 because run A conflicts with it.
- **Length:** pilots 20k steps; full run ~160k steps on aisrc8 4×PRO6000 (duration measured in the smoke run).
- **Selection:** v8-dev `macro_eer_bal`, `averaged_top5`, declared before training. The 16 public eval sets are never scored during development.

## 4. Dataset v8
Unchanged from v8_gigaam_plan.md §4. The data plan does not depend on the backbone. Summary:
- **Public, train splits only:** v8a whitelist base + full SpoofCeleb train, full SpeechFake BD, full Codecfake-Xie (−R4), MD en/zh train, ASV19 LA train, DFADD train, WaveFake, ASV2015 train, ReplayDF train, FoR training. Bona: LibriSpeech-960 (−LibriSeVoc/SONAR chapters), GigaSpeech, CN-Celeb2, AISHELL-3 (−R4), CV train.tsv (−XMAD), MLS non-en.
- **Internal:** ElevenLabs (voice-disjoint), AIHub (FreeCommunication, Noisy_Env_Command, SV, K-SASV), April synthesizers, Sora/Veo/Seedance/WAN/KlingAI, telephony, DSD pool.
- **New TTS via Synthesizer:** Qwen3-TTS ×3 modes, VoxCPM2, OmniVoice, MeanVC2, Ming3, Zonos3, Kani-TTS/2, MOSS, VibeVoice, Voxtral, Magpie, Mira, ElevenLabs/MiniMax APIs. Vevo2/EZ-VC are non-commercial: tagged and separable.
  - References come from train splits only. Matched bona from the same speakers. Target ~250–400k.
  - 2–3 engines are held out for dev.
- **Hard spoof:** redteam FoeGlass corpora, keeping only ASV19-train-referenced runs (no VCTK refs). Quota 3–5%.
- **Registry gate R1–R5 on everything, plus provenance (reference audio and text) for generated data.**
- **v8-dev:** speaker-held-out public slices + internal hold-outs + held-out engines + a codec-augmented copy. ~60–80k utts as WebDataset shards.

## 5. Inference / submission
- Fbank + CMVN stay inside the ONNX graph. TRT FP16 parity vs PyTorch fp32; keep the fbank in fp32 if needed. 10 s cap, single mode.
- Reviewer API = same engine + key + model hash. Score the official package once, then submit closed-source.

## 6. Order and gates
| Step | Work | Gate |
|---|---|---|
| 0 | Download w2v-bert-2.0; TorchFbank+CMVN; model wrapper + MHASP; parity vs HF extractor; padding invariance; ONNX/TRT export test; throughput/memory on 5090 + PRO6000 | feature diff < 1e-3; padded == unpadded; TRT runs |
| 1 | Data ingest + registry gate + redteam filter + v8-dev shards + compliance report | rule trail for every row |
| 2 | TTS campaign (in parallel) | provenance logged |
| 3 | Pilots 20k on v8-dev: P1 w2v-BERT+MHASP vs XLS-R+TCM (v7 recipe), P2 layer mix vs last, P3 aug suite on/off, P4 crop 6 s vs 12 s | pick by v8-dev |
| 4 | Full train (winner) on aisrc8 | — |
| 5 | Internal eval (TRT 10 s) → freeze → export → API → official scoring once → submit | go/no-go on internal only |

## Correction 2026-12-07
- `KISA_NEW20_ssr_v3_qwen3` removed from the data plan.
  - It holds 20 wav files (44.1/48 kHz, 2–4 min each, ~1 h in total) with no protocol or labels.
  - The earlier "Korean Qwen3-TTS" description was a guess from the folder name.
- Qwen3-TTS spoof data will come from the Synthesizer campaign instead (Qwen3-TTS Base/CustomVoice/VoiceDesign; ko/de/en/zh…).

## Step 0 result (2026-12-07, aisrc7)
- Model: `src/models/components/w2vbert_mhasp.py` (KaldiFbank conv1d port + w2v-BERT 2.0 + layer mix + MHASP + head), 585.9M params.
- Fbank vs HF extractor: max 9.2e-5. Padding invariance: 2.3e-4 logits.
- Throughput on 1×5090, bf16: 420–500 audio-s/s at 120 audio-s/batch. With grad-ckpt, 360–400 audio-s/s at 480 audio-s/batch (14.6 GiB).
- ONNX export (external data, 2.35 GB) works. TRT on 10 s clips:

  | Precision | Max diff | Latency |
  |---|---|---|
  | FP32 | 2.9e-6 | 14.3 ms |
  | **BF16** | 2.5e-4 | 10.2 ms |
  | FP16 | 6.7e-3, not fixed by pinning layers to FP32 | — |

  Proposal: TRT **BF16** for v8 eval and the reviewer API. Re-check on a trained checkpoint.
- PRO6000 throughput not yet measured: aisrc8 has no `.venv-dec2026`. GPUs 2–3 are free; GPUs 0–1 hold 27 GB and 9 GB from other jobs.
