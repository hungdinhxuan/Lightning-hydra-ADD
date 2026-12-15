# v8 dataset overview: internal benchmark only (revised 2026-12-07)

**Scope (user):** no Speech-DF-Arena / SpoofRadar submission.
- All public splits may be trained on, except the held-out benchmark suite (A).
- In-house data is kept as is.
- Large corpora are capped (user, 2026-12-07).
- Leak rules R4/R5 still apply: no copies or derivatives of benchmark audio in train (ITW segments, ASV21 LA eval, LibriSeVoc, VCTK bona, AISHELL-3/VCTK recordings that are Codecfake/DFADD/XMAD eval bona, CV clips in XMAD, LibriTTS/LibriSpeech chapters in LibriSeVoc/SONAR, MLAAD files in v7–v10 protocols).

## A. Held-out benchmark (never trained on, never used for selection)
| Set | Size |
|---|---:|
| Arena-14 eval: ITW, ASV19 LA eval, ASV21 LA, ASV21 DF, ASV5 eval, FoR test, Codecfake C1–C7, ADD22 T1/T3, ADD23 R1/R2, DFADD test, LibriSeVoc (all), SONAR | 2.34M |
| XMAD-Bench | 368k |
| SpoofCeleb evaluation | 91k |
| Deepfake-Eval-2024 | 2k |
| CodecFake+ CoSG eval + CoRS eval (p227/p228) | 0.9k + 23k |
| MLAAD v7–v10 ("only" protocols) | 314k |
| KIPoT 2026 eval / German2026 / DSD-Corpus ACMCCS eval | 329k / 11k / 73k |
| LRLspoof: 20% held out by TTS system | ~260k |
| ElevenLabs v4 hold-out voices (40%), 2–3 held-out engines from the new TTS campaign | — |
| Existing suites: ultrashort, 4-lang balanced (sr_bench_nov2026), Chinese new-TTS, J-SpAW, ShiftySpeech, RADAR, MLADDC test | — |

## B. Train: public spoof / mixed (caps applied)
| Corpus | Splits | ~Utts used | Available | v7 |
|---|---|---:|---:|---:|
| Codecfake (Xie) | train+dev (−R4) | 886k | 886k | 224k |
| SpeechFake BD | train+dev+test | **600k cap** | 1.17M | 226k |
| SpeechFake MD (all langs) + Real | all | 490k | 490k | 227k |
| CodecFake+ CoRS | train (no p227/p228) | **450k cap** | 1.37M | 228k |
| LRLspoof | 80% (by TTS system) | **400k cap** | 1.04M | 0 |
| SpoofCeleb | train+dev | **350k cap** (~25k spoof/attack + ~100k bona) | 2.60M | 459k |
| ASVspoof 5 | train+dev | 322k | 322k | 272k |
| CodecFake (Wu) | all | **300k cap** | 664k | 0 |
| MLAAD v1–v6 | v6 protocol minus v7–v10 files | ≤350k | 350k | 70k |
| DFADD | train+dev | ~160k | download | 0 |
| STOPA | EET+TEE+Trials (−R4) | **150k cap** | 711k | 79k |
| LlamaPartialSpoof | all (−R4) | 126k | 126k | 126k |
| PartialSpoof | all | 121k | 121k | 25k |
| WaveFake | all | 118k | download | 0 |
| FoR (all versions) | training+validation | 65k | 65k | 65k |
| ADD 2022 | train+dev | 55k | 55k | 55k |
| ASVspoof 2019 LA | train+dev | 50k | 50k | 0 |
| EchoFake | train+dev | ~40k | 40k | 10k |
| ReplayDF | all | 38k | 38k | 0 |
| PartialEdit | all (−R4) | 31k | 31k | 31k |
| HAD | train | 27k | 27k | 27k |
| ADD 2023 T1.2 / T1.1 train | only if not duplicates of ADD22 | TBD | — | 0 |
| **Subtotal** | | **~5.1M** | | |

## C. Train: public bona fide
| Corpus | ~Utts |
|---|---:|
| GigaSpeech XL (sample) | 885k |
| CN-Celeb 1+2 | 525k |
| LibriTTS(-R) (−LibriSeVoc/SONAR chapters) | 350k |
| LibriSpeech 960 h (−same chapters) | 281k |
| CommonVoice, all splits and languages (−XMAD clips), sample | 300k |
| VoxCeleb1 (SpoofCeleb a00) + VoxCeleb2, sample | 300k |
| MLS non-en | 120k |
| AISHELL-3 (−eval-bona IDs) | 80k |
| AudioSet human sounds | 21k |
| **Subtotal** | **~2.9M** |

## D. Train: in-house
| Source | ~Utts |
|---|---:|
| AIHub FreeCommunication (sample of 2.33M) | 400k |
| AIHub SV (sample of 6.61M) | 300k |
| FEB internal synths, Sora/Veo3/Seedance/WAN, KlingAI, telephony, DSD pool | 250k |
| AIHub Noisy_Env_Command (sample of 1.59M) | 200k |
| April 2026 synthesizers (OmniVoice 50.7k, VoxCPM2 30k, MiraTTS 3k) | 84k |
| ElevenLabs Nov/Dec 2026 + older (60% voices) | 20k |
| K-SASV Training+Validation | 5k |
| **Subtotal** | **~1.26M** |

## E. Train: new TTS campaign (Synthesizer, aisrc8 gateway)
~300k utts:
- **Engines:** Qwen3-TTS ×3 modes, VoxCPM2, OmniVoice, MeanVC2, Ming3, Zonos3, Kani-TTS/2, MOSS-TTS, VibeVoice, Voxtral, Magpie, Mira, Vevo2/EZ-VC, ElevenLabs/MiniMax APIs.
- **Languages:** 8+.
- **Inputs:** references and texts from the train side only; matched bona.
- **Held out for the benchmark:** 2–3 engines.

## F. Hard spoof
Redteam FoeGlass corpora (qwen_tts / voxcpm2 / omnivoice / ElevenLabs), minus VCTK-referenced runs. ~15k utts, sampled at a 3–5% quota.

## G. Selection dev (separate from A)
~80k utts:
- speaker-disjoint slices of the train corpora;
- in-house hold-outs;
- one held-out TTS engine;
- a codec-augmented copy.

## Totals
- **~9.5M utterances** (B 5.1M + C 2.9M + D 1.26M + E 0.3M + F). Roughly 4.3M bona / 5.2M spoof, ~12–14k h, against 3.55M / 5.1k h for v7.
- The Teffic sampler balances spoof by generator and bona by corpus, so the caps trim redundancy inside a unit without dropping any generator.
- **Budget on aisrc7** (2×5090, bf16, w2v-BERT, ~760 audio-s/s): ~25 h per ~67M audio-s seen.

## Proposal: v8-lean (2026-12-07, pending user OK)
**Why the cap can be computed.** A 25 h run draws ~13M samples (67M audio-s at ~5 s). The balanced sampler gives half to spoof spread over ~300 generator units, so ~20k draws per unit. It gives half to bona spread over ~20 corpora, so ~300k draws per corpus. Unique clips beyond that are rarely or never seen. Hence:
- spoof: **≤20k per generator unit**;
- bona: **≤300k per corpus** (≤150k per AIHub corpus);
- one corpus per recording source (e.g. LibriSpeech **or** LibriTTS, not both).

| Change | From → to |
|---|---|
| Codecfake-Xie: 6 codec units × 20k + bona left after R4/R5 | 886k → ~150k |
| SpeechFake BD: 20k per generator | 600k → ~450k |
| SpeechFake Real (overlaps AISHELL/LibriTTS/CV) | 230k → 100k |
| CoRS: 10k per codec (31) | 450k → ~310k |
| LRLspoof: 20k per TTS system | 400k → ~200k |
| SpoofCeleb spoof: 20k per attack (10) | 250k → 200k |
| CodecFake-Wu: 20k per codec | 300k → ~200k |
| DFADD: 20k per generator (5) | 160k → ~100k |
| LlamaPartialSpoof (partial pool has a fixed quota) | 126k → 60k |
| GigaSpeech, CN-Celeb | 885k / 525k → 300k each |
| LibriTTS (same recordings as LibriSpeech) | 350k → 0 |
| VoxCeleb1+2 | 300k → 200k |
| AIHub FreeComm / SV / Noisy: 150k each | 900k → 450k |

**Totals:** B ~3.35M + C ~1.6M + D ~0.81M + E 0.3M + F ~15k ≈ **~6.1M utts** (from 9.5M).
- No generator is lost.
- The share each unit gets from the sampler is unchanged.
- Less ingest work and disk.

## FINAL: v8-lean (user OK 2026-12-07)
- **Caps (stored data):**
  - Spoof generator: `min(60k, max(20k, 2k × n_languages))`, split evenly over languages, ≤2k per language for multilingual generators.
  - Bona corpus: ≤300k (AIHub ≤150k per corpus), split evenly over languages.
  - Not both LibriSpeech and LibriTTS.
- **Sampler:** generator-balanced spoof and corpus-balanced bona, as in Teffic (α→0, equal per unit). Inside a unit, pick the **language first** (uniform), then the clip. Every index row carries `lang`.
- **Pools:** main / short / partial / hard (redteam 3–5%).
- **Target:** ~6.4M utts. Benchmark A held out; R4/R5 leak rules apply.
- **Ingest layout:** `/data/hungdx/v8/ingest/` (adapters → candidates → selection → materialise to 16 kHz mono FLAC on `/home/hungdx/v8_data` (root fs, ~400 GB free) → index).

## Decisions 2026-12-07 (user, after the adapters ran)
- **VCTK bona, option (a):** keep VCTK bona. The same rationale is applied to AISHELL-3: keep the source recordings that Codecfake C1–C7 reuses as bona.
  - Report the bona sides of the ASV19/21 LA and Codecfake benchmarks as contaminated.
  - DFADD/CoRS eval (p227/p228) and XMAD keys stay excluded.
  - Switch: `ALLOW_CODECFAKE_SOURCE_BONA` in `select_v8.py`.
- **Sampler:** Teffic way. Equal share per spoof generator, equal bona per corpus. Storage caps and in-generator language balancing are kept (v8-lean).
- **Added (VeriSpoof-Plus source):** ASVspoof2015, all splits. Download and adapter in progress.
- **Added:** LJSpeech (13.1k) + JSUT (~7.7k) bona to pair with WaveFake.
- **EchoFake `replay_bonafide`** is NOT used.

## Final selection (2026-12-07)
- **Files** (`/data/hungdx/v8/selection/`):
  - `v8_train.tsv`: 5,983,524 rows (bona 2,851,299 / spoof 3,132,225).
  - `v8_dev.tsv`: 118,907 rows.
  - `v8_fastval.tsv`: 20,005 rows.
  - Every row carries `model` (spoof model family) and `lang`.
- **Built by:** `select_v8.py`, then `postfix_v8.py` (drops FEB repacks and April-2026 benchmark files, adds cv_sps, adds model families), then `rebuild_dev_v8.py`.
- **Dev:**
  - Stratified by spoof model family (178 families, median 500 rows) and bona corpus (33 corpora, median 1500 rows).
  - Language-even.
  - Speaker-disjoint within each group; 41.7k train rows were removed to keep it so.
- **Sampler:** two-level balancing, model family → unit → language → clip. Weight per family is `n / max(n, 2000)`: a floor of 2000, like v7's `balance_floor`. Without the floor, tiny families (FEB trim_librosa 2 rows, SNS 7, minimax 23, KlingAI 97, …) would be replayed ~1000×; with it, at most ~9×. The same floor applies to bona corpora (1-phone 30, telephony 91).
