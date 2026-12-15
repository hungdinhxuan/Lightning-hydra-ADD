# v8: w2v-BERT 2.0 backbone + Teffic-style data (public, compliant) + internal data (plan 2026-12-07)

Reference: Teffic-Audio (arXiv 2607.28351, Amphion), #1 on SpoofRadar, pooled EER 1.454 on Arena-14.

## What Teffic does (facts from the report)
- **Model:** w2v-BERT 2.0 (24 Conformer blocks, d=1024), full end-to-end training. Head: MHASP (4 heads, mean+std → 2048) → MLP 2048→1536→1024 → MLP 512 → 1 logit, BCE. 590M parameters in total.
- **Backbone ablation (pooled EER):** XLS-R 300M 6.08, XLS-R 1B 4.42, WavLM-L 4.33, w2v-BERT 2.0 1.45. Pooling: MHASP 1.45 vs MP 2.27 vs ASP 2.34. Depth: 12 blocks 2.32, 24 blocks 1.45.
- **Recipe ablation (pooled EER):** random sampling 7.16 → generator/source-balanced sampling (M=1000 per spoof unit, equal bona spread over corpora) 6.46 → + bona supplement 5.44 → + diverse augmentation 1.45. RawBoost alone hurt: 24-E rose to 17.8.
- **Augmentation:** p=0.5, 1–2 ops per sample. Ops: RawBoost 1/2/3, RIR, MUSAN (noise 5–30 dB, speech 15–30, music 10–30), pitch ±1 semitone, LP/HP/BP filters, time mask 1–10%, codecs (MP3, Vorbis, Opus, AAC, Speex, GSM, G.711, G.723.1, Encodec), packet loss 1–10% with 20 ms packets.
- **Data:** ASVspoof2015 (9,404/184,000 = the **eval** set), ASV19LA train, ASV5 train, ADD2022, ADD2023 T1, FoR, SpoofCeleb (full 2.3M spoof), ReplayDF, DFADD (full), MLAAD, **LibriSeVoc (full = Arena eval)**, SpeechFake BD, WaveFake, CodecFake. Bona supplement: LibriSpeech 281k, AISHELL-3 88k, GigaSpeech 885k, CN-Celeb 525k, CommonVoice 168k.
- **Not stated:** optimizer, LR, batch, steps, crop length, dev set.

## Our v8 = Teffic recipe minus the non-compliant parts plus our internal data
### Excluded vs Teffic (Arena: no public dev/eval; SpoofRadar: no eval-set use)
- **LibriSeVoc:** all of it. Arena evaluates the whole corpus.
- **ASVspoof2015:** eval and dev excluded, train only (3,750 bona / 12,625 spoof).
- **DFADD:** train split only (HF `isjwdu/DFADD`), never test.
- **ADD2022/2023:** train only. ADD2022 dev excluded. ADD2023 T1.2 train only if it is not a copy of ADD22 dev.
- **FoR:** training partitions only, of every version (norm/original/2sec/rerec).
- **Registry rules R4/R5 still apply:** copies and derivatives of eval bona recordings (AISHELL-3/VCTK in Codecfake, CV in XMAD, LibriTTS in LibriSeVoc/SONAR), all raw VCTK bona, and LibriSpeech chapters (spk-chapter) that occur in LibriSeVoc/SONAR.

### Public train data (status)
| Source | Size (target) | Status |
|---|---|---|
| ASV5 train, ADD22 train, FoR training, Codecfake-Xie train (full minus R4), SpeechFake BD train (full 629k), HAD, EchoFake train, PartialSpoof train, MLAAD v6, STOPA EET | — | have; full versions on .52 / `/datad` |
| ASV19 LA train | 25,380 | copied to `/data/hungdx/v8/data` |
| SpoofCeleb train **full** (~2.3M spoof, 10 attacks) | ~2.5M | `/datad/Datasets/spoofceleb` (v7 used 228k) |
| SpeechFake MD train (en+zh, 62,568) | 62k | .52, ingest |
| DFADD train, WaveFake, ASVspoof2015 train, ReplayDF train | ~350k | download or verify split |
| Bona: LibriSpeech train-960 (minus LibriSeVoc/SONAR chapters), GigaSpeech XL (up to 885k), CN-Celeb2, AISHELL-3 train (minus R4), CommonVoice **train.tsv** only (minus XMAD clips), MLS non-en | ~2.5M | partly have |

### Internal data (not publicly licensed, so allowed; still checked against the registry)
- **ElevenLabs:** v4 Dec2026 (En/Ko/Ja/Ch on NAS), Nov2026, earlier FEB ElevenLabs. Voice-disjoint split, hold-out voices go to dev.
- **AIHub:** FreeCommunication, Noisy_Env_Command and SV as bona; K-SASV Training/Validation; Korean VITS/TTS.
- (removed 2026-12-07: KISA_NEW20_ssr_v3_qwen3 is only 20 long recordings with unknown labels and provenance, not a Qwen3-TTS corpus)
- **2026 April synthesizers** (VoxCPM2 etc.), Jiwon/Sora/Veo3/Seedance/WAN, KlingAI, telephony, DSD pool internal synths.
- **Generated:** TTS_models_2026 (Qwen3-TTS, VoxCPM2, Vevo2, OmniVoice, EZ-VC) on train-split text and speakers only (LibriTTS train, AISHELL-3 train, MLS train, AIHub).
- **Kept as internal eval only:** KIPoT, German2026 (Gottingen), DSD-Corpus ACMCCS, MLAAD v7–v10, ElevenLabs hold-out voices.

## Model and training changes
1. **Backbone:** HF `facebook/w2v-bert-2.0` (`Wav2Vec2BertModel`, fbank 80 × stride-2 input, attention_mask supported) + MHASP head. Replaces XLS-R 300M + TCM. Keep mask-aware full-length bucketing. 2-logit CE (keeps the TRT/score contract; equivalent to BCE).
2. **Sampler:** Teffic scheme. Spoof unit = generator (M=1000 per unit per "epoch"); bona spread equally over corpora. This is close to our α-balanced sampler, use α→0 with floor 1000.
3. **Augmentation:** full Teffic suite on the fly, p=0.5, 1–2 ops. Encodec is GPU-heavy, so precompute a pool or run it on GPU inside the loader. Note: this conflicts with our run-A finding (a codec pool hurt in a short fine-tune). Teffic's from-scratch result is the stronger evidence. Verify with a pilot on v8-dev, not on eval sets.
4. **Training:** full FT, bf16, layer-wise LR (backbone lower). Steps and batch tuned on v8-dev only. Expect ~2× slower per step than XLS-R 300M; aisrc8 4×PRO6000 is preferable.
5. **Selection:** v8-dev (speaker-held-out public train slices + internal hold-outs), `averaged_top5`, declared in advance.
6. **Export:** fbank front-end computed on GPU before the TRT engine (or folded into ONNX). Parity test against PyTorch. 10 s cap (D3). The reviewer API uses the identical pipeline.

## Order
0. Download w2v-BERT 2.0. Smoke-test the HF model with masks and bucketing (throughput, memory).
1. Internal dataset inventory + registry audit. Download DFADD train, WaveFake, ASV2015 train; verify ReplayDF/LlamaPS/PartialEdit/CV splits.
2. Build the v8 index (whitelist + R1–R5 + internal) and v8-dev shards; write the compliance report.
3. Pilots, 20k steps each, judged on v8-dev only: (a) XLS-R+TCM vs w2v-BERT+MHASP on the same data; (b) with vs without the Teffic augmentation suite.
4. Full train of the winner, then internal eval (TRT 10 s), then freeze, export, reviewer API, score the official package once, submit closed-source.

## Candidate frontend: GigaAM-Multilingual-v2 (user request 2026-12-07)
- **What it is:** `ai-sage/GigaAM-Multilingual-v2`, revision `ssl` (the other revision is `rnnt`). MIT license. Released 2026-11.
- **Architecture (paper arXiv 2607.10371):** Conformer, 24 layers, d=1024, RoPE. Mel-spectrogram input, 25 Hz frames (40 ms). Model card says ~776M parameters in total.
- **Pretraining:** HuBERT-style masked unit prediction (K=1000), in-house audio. Hours reported as 10M (model card) or 2M (paper). 70+ languages; ASR covers 21 languages, Russian/CIS-centric, with no ko/zh/ja.
- **Loading:** needs `trust_remote_code` and `transformers<5`, which conflicts with our env (5.25). Use the `gigaam` package (pure torch) instead. ONNX export is supported.
- **Risks:**
  - No published anti-spoofing evidence.
  - 25 Hz frames are 2× coarser than XLS-R / w2v-BERT.
  - Mel input loses phase.
  - Weak coverage of ko/zh/ja.
  - Padding-mask support is unverified.
- **Plan:** cheap frozen-encoder probe first, then a 20k-step fine-tune pilot against w2v-BERT 2.0 (same data, MHASP head, judged on v8-dev + internal sets only).
