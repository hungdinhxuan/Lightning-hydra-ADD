# v8a: whitelist index and Commercial submission to SpoofRadar (plan 2026-12-07)

## 0. Compliance target
- **SpoofRadar** (16 eval sets): Arena-14 + XMAD-Bench + SpoofCeleb. No eval-set use in any form, and that includes performance feedback.
- **Speech-DF-Arena**, which is stricter: no dev or eval set of any public dataset.
- v8a must satisfy both, so one model can be submitted to either leaderboard.
- The recipe is frozen **before** any score on the 16 sets is seen. Those scores are produced once, for the submission only.

## 1. Eval exclusion registry (`/data/hungdx/v8/registry/`)
| Set | Source for IDs/hashes | Bona derives from |
|---|---|---|
| Arena-14 | `/data/hungdx/arena14/{protocols,audio}` (2.34M) | VCTK, AISHELL-3, LibriTTS, MLS-en, ITW, FoR sources |
| XMAD-Bench | HF `SpeechAntiSpoofingBenchmarks/XMAD` labels (368,085) | CommonVoice ar/de/en/es/ro/ru/zh, VoxPopuli ro, AISHELL-3 |
| SpoofCeleb eval | SpoofCeleb release protocol (eval split) | VoxCeleb1 eval speakers |

The registry stores per file: SHA-256 of the PCM, a normalised source ID (CV clip, AISHELL `SSB…`, VCTK `pXXX_YYY`, LibriTTS, M-AILABS stem, FEB `<id>_r…` stem) and the speaker.

## 2. Whitelist rules (first match wins)
1. Keep only `original_subset == train`, or a dataset with no split that is not eval-only.
2. Drop any utterance whose **normalised source ID** or **SHA** is in the registry, on both labels. This covers spoof cloned from eval audio.
3. Drop every public dev/eval split (Arena rule).
4. Drop MLS-en (ASV5 bona source) and LibriSeVoc in full.
5. **VCTK bona:** the ASV19/21 LA eval bona are VCTK recordings under anonymised IDs, so they cannot be ID-matched → drop all VCTK bona (~41k, 2.5% of bona). Decision D2.
6. MLAAD spoof whose M-AILABS stem collides with XMAD mailabs spoof (17,035): hash-check against the XMAD audio. Drop on identity; on collision only, keep.

Overlaps already found in v7: XMAD 19,642 (AISHELL-3 bona 896, FEB CV 729, SpeechFake MD 974, MLAAD stem collisions 17,035).

## 3. Sources
**Kept from v7, train splits only:** ASV5 train, ADD22 train, FoR training, Codecfake-Xie train, SpoofCeleb train (+ VoxCeleb1 a00), SpeechFake BD train, HAD train, EchoFake train, PartialSpoof train, MLAAD v6, CN-Celeb2, AISHELL-3 train (minus registry), MLS non-en train, GigaSpeech XL, ElevenLabs v4, internal-only FEB/April sources, CoRS train (no p227/p228), STOPA EET.
**Dropped:** everything flagged red/orange in `/data/hungdx/v7/compliance/v7_flagged.tsv`, STOPA TEE, LlamaPartialSpoof and PartialEdit (unless a train split is proven), CV May subset (unless clip IDs map to CV train.tsv).
**Added (tier A, on disk):** ASV19 LA train (25,380), full Codecfake-Xie train (~740k), full CoRS train (42,965 × 31), SpeechFake MD `train_all.csv`, full EchoFake train (~40k), MLADDC-T4 Train, ReplayDF train (if a split exists), MLAAD v7–v9 (D1).

## 4. Selection dev (`v8-dev`)
- Speaker-held-out slices of the train splits: ASV5, SpoofCeleb, Codecfake-Xie, SpeechFake BD/MD, MLS, AISHELL-3, GigaSpeech, CN-Celeb2, plus internal sets (KIPoT, German2026, DSD-Corpus, ElevenLabs held-out voices).
- None of these may appear in the registry.
- About 80–100k utterances. Monitor `macro_eer_bal`. Checkpoint = `averaged_top5`, declared before training.

## 5. Training (recipe frozen = v7 recipe, no tuning on eval)
- HF XLS-R 300M + masked TCM, layer mix, generator-balanced sampler α 0.3.
- Steps scaled to data: 140k → ~180k on 2×5090, ~15 h. Launch with setsid.

## 6. Closed-source submission (decided 2026-12-07; no commercial product yet)
- **Form fields:** category Closed-source; evaluation method self-evaluated (managed testing is open-source only); paper or documentation URL (optional); **Reviewer Access Notes (required)**: "reviewer-only reproduction procedures, access restrictions, or required credentials"; parameter count; system description; declarations. The review text says closed systems "would be checked through reviewer-only access".
- **Reviewer access (D4):** a private HTTPS scoring endpoint with a per-reviewer key that returns P(spoof). It must reproduce the submitted scores bit-for-bit: same TRT FP16 engine, same resampler, same cap (D3). Pin the model hash per system version. Weights are never shared. Fallback if needed: reviewers send audio and we return scores together with the hash.
- **Deployment:** inference_release worker (TRT). Optionally a short documentation page (model card: architecture, parameter count, training-data policy, version hash).
- **Scores:** official protocol package (needs the user's login) → CSV `sample_id,score` in the official row order → automatic validation.
- **Declarations:** v8a can tick "no eval use". In the description, disclose honestly that earlier internal experiments consulted public benchmark scores and that v8a was frozen without them.
- XMAD-Bench is CC BY-NC-SA: our model never trains on it. The evaluation use is SpoofRadar's own choice, so only note it.

## 7. Order
1. Build the registry and audit script, run them on v7 (expect ≥ the known 175k + XMAD 19.6k) — ~0.5 day.
2. Ingest tier A into registry shards; build the v8a index, v8-dev and the compliance report (counts, rules, checksums) — ~1 day.
3. Smoke test, then train — ~15 h.
4. Internal eval only (TRT 10 s): KIPoT, German2026, DSD, new TTS. Go/no-go decided **without** the 16 sets.
5. Deploy the reviewer endpoint, score the official package once, submit as Closed-source.

## Decisions (user, 2026-12-07)
- Category **Closed-source**, self-evaluated. No commercial product yet.
- D1: **no** MLAAD v7–v9 in train; the internal MLAAD v7–v10 evals stay valid.
- D2: **drop all VCTK bona**.
- D3: **10 s cap** for both the submission scores and the reviewer endpoint (TRT FP16, single mode).
- D4: reviewer access = **private HTTPS API + per-reviewer key**, model hash pinned.

## Status 2026-12-07 (index draft built, nothing trained)
- Registry: `/data/hungdx/v8/registry/` (keys.py, build_registry.py, audit_index.py), 2.26M namespaced source keys.
- Draft index: `/data/hungdx/v8/index/v8a_train.tsv`, main pool 2,590,018 utts (bona 1,283,214 / spoof 1,306,804, 3,867 h), plus the partial pool (PartialSpoof train, 32,135). Drop reasons are in `v8a_dropped.tsv`.
- Dropped by rule: R1 206,227; R2 LlamaPS 126,487 / PartialEdit 31,408 / STOPA TEE 33,199 / CV clips 103,145; R3 SpeechFake MD 223,089 (official MD train = en+zh only, cross_lingual/train.csv); R4 101,982; R5 VCTK bona 35,869. Added: ASV19 LA train 25,380.
- v8-dev draft: `v8_dev.tsv`, 39,562 utts over 25 corpora, speaker-held-out (~106k train rows removed for speaker disjointness).
