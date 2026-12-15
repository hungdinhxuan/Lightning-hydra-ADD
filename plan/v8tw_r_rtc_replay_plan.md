# v8tw-r: continual fine-tune of v8tw for RTC robustness + replay + LibriTTS bona

Status: RUNNING (2026-12-15 02:09). Run `/home/hungdx/v8_runs/v8tw_r_10k_20261215`, config
`configs/experiment/dec2026/v8tw_r.yaml`, pools in `/home/hungdx/v8_runs/v8tw_r/index/`, eval chain
`/home/hungdx/v8_runs/v8tw_r/scripts/chain_eval.sh` (log `/home/hungdx/v8_runs/v8tw_r/logs/chain_eval.log`).
Deviations from plan: ASV19 PA only 27,406/54,000 train files usable (rest corrupt on /AISRC6_nvme3);
LibriTTS 17,044 utts after removing bench34 librisevoc gt; RTC pool 59,630 clips; full val every 2k steps.

## Goal
- Raise RTCFake eval **Macro-F1 noisy** (v8tw: 93.18; weakest cell noisy/en 89.6; also watch echo).
- Fix replay miss (jspaw_pa: v8tw misses 92.5% replay @thr 0, EER 18.75 vs v7 15.25).
- Fix LibriTTS bona false rejects (sonar EER 2.57 vs v7 0.30; 4.88% LibriTTS test-clean bona rejected).
- Constraint: bench34 All must not regress vs v8tw **3.82** (tolerance to agree, proposal ≤ +0.10).

Note: v8tw already has RTCFake train+dev in its training index (80,428 files) → RTCFake eval is in-domain
for v8tw (Macro-F1_final 95.06). Gains here are about the noisy/channel cells, not OOD generalisation.

## Decisions (user, 2026-12-15)
- Continual fine-tune from v8tw with rehearsal of v8 data (not a 140k retrain, not LoRA).
- Replay data: **ASV19 PA train only** (no simulated replay aug).
- Metric: RTCFake Macro-F1 noisy (esp. en/echo) up, bench34 not down.

## Data
| Pool | Source | Size | Label | Notes |
|---|---|---|---|---|
| Rehearsal | v8 train index (`/home/hungdx/v8_runs/index_vs/v8_train.tsv`, 6.63M rows) | sampled | both | unchanged V8TrainStream + Teffic aug |
| RTC-aug | RTCFake train/dev **offline** subset (already in v8) + generic v8 bona/spoof subset | pre-render ~60k clips | both | RTC-SDD `rtc_aware_v1_noisy_focus` (noise/echo → NS → AGC → Opus/SILK/AAC + packet loss) — apply to **both labels** to avoid channel=bona shortcut |
| Replay | `/AISRC6_nvme3/ASV2019_PA/PA/ASVspoof2019_PA_train` | 54,000 (5.4k bona / 48.6k spoof) | replay = spoof | simulated replay only; real-room replay (jspaw_pa, ReMASC) stays as held-out eval |
| LibriTTS bona | `/AISRC6_nvme3/Real/LibriTTS.zip` (train-clean-100 only) | ~33k utt / ~54 h | bona | original LibriTTS, **not** LibriTTS-R (neural restoration ≈ resynthesised). Speaker-disjoint from test-clean (sonar) — verify with speaker list before use |

Leakage checks before training: file hash + speaker overlap of new pools vs bench34 / RTCFake eval / sonar.

## Sampling (rehearsal mix)
Per batch quota: **60% rehearsal v8 / 20% RTC-aug / 10% ASV19 PA / 10% LibriTTS bona**
(reuse quota logic from `src/data/replay_pilot.py`; label balance kept 50/50 inside each pool where possible).

## Training
- Init: `/home/hungdx/v8_runs/v8tw_140k_20261213/checkpoints/averaged_top5.ckpt`
- Config: new `configs/experiment/dec2026/v8tw_r.yaml` based on `v8_w2vbert_teffic` + `v6_replay_pilot` pattern
- LR 1e-5 (cosine, warmup 250), **10k optimizer steps** (~1.5 h at 520 ms/step), 120 s × accumulate 2, aisrc7 2×5090 bf16
- Validation: fast every 1k steps (v8_fastval + RTCFake dev noisy + ASV19 PA dev), recovery ckpt every 1k
- Average top-3; run detached, backup ckpts to `/NAS2_backup/`

## Evaluation (auto after train)
1. RTCFake eval (aisrc8 GPU 0, TRT BF16, 10 s): Macro-F1_final / clean / noisy, per lang × noise type.
2. jspaw_pa, remasc, realcomm, sonar (full).
3. bench34 `SUBSET=1` first; full bench34 only if subset passes.
Compare v8tw vs v8tw-r.

## Steps & ETA
| # | Step | ETA |
|---|---|---|
| 0 | Free disk: `/data` is 100% (11 GB free), root 95% — needs user OK on what to delete/move | — |
| 1 | Unpack LibriTTS train-clean-100, build PA + LibriTTS index rows, leakage check | ~1 h |
| 2 | Pre-render RTC-aug pool with RTC-SDD venv (CPU, ~28 workers), write shards | ~2–3 h |
| 3 | Quota sampler + config + 300-step smoke | ~1 h |
| 4 | Fine-tune 10k steps | ~1.5 h |
| 5 | Eval (RTCFake + replay/sonar + bench34 subset) | ~1.5 h |
Total ≈ 7–8 h.

## Risks
- ASV19 PA is simulated replay; may not transfer to real-room replay (jspaw_pa). Measure, don't assume.
- RTC-aug on both labels can shift the threshold; check bona recall on clean sets.
- LibriTTS bona may lower spoof recall on LibriTTS-derived spoof (codecfake_wu, cors, speechfake) — watch these in bench34.

## Results (2026-12-15)
- Full dev (v8_dev) averaged ckpt macro EER: v8tw 0.22% -> v8tw-r 0.30%.
- RTCFake eval 121k (in-domain for both): Macro-F1_final 95.06 -> 95.57 (clean 99.46 -> 99.31, noisy 93.18 -> 93.97,
  noisy/en 89.62 -> 89.59, noisy/zh 94.41 -> 95.54, echo 91.35 -> 90.27); pooled EER 0.93 -> 0.77.
- bench34 SUBSET=1 (RealComm OtA = spoof): All 3.16 -> 3.13 (tie), Channel 9.21 -> 8.23; jspaw_pa 19.00 -> 13.57,
  sonar 2.57 -> 0.30, unb_telecom 37.4 -> 31.9, remasc 21.2 -> 18.9; regressions ADD23 R2 1.74 -> 2.97, R1 0.56 -> 0.97,
  ASV21 LA 1.81 -> 2.33, partialspoof 1.60 -> 2.20, RealComm 8.52 -> 10.86 (OtA detection 74% -> 53%).
- Files: /data/hungdx/v8/eval/bench34_sub_v8twr.txt, /data/hungdx/arena14/trt10s/ood/rtcfake/metrics.tsv
