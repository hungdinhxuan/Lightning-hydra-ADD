# RTCFake Macro-F1_final > 99 (post-challenge, open condition)

Status: RUNNING (approved 2026-12-15 "lam het di"). Orchestrator `/home/hungdx/v8_runs/v8tw_rn/scripts/run_all.sh`
(log `/home/hungdx/v8_runs/v8tw_rn/logs/run_all.log`): render -> decode scan -> train
`/home/hungdx/v8_runs/v8tw_rn_10k_20261215` (config `configs/experiment/dec2026/v8tw_rn.yaml`) -> chain_eval.
14:12: chain_eval replaced by `scripts/chain_fast.sh` (log `logs/chain_fast.log`): RTCFake stratified **20%**
(`/data/hungdx/v8/eval/rtcfake_ab/sub20.tsv`, 24,222 utts, all 181 speakers) scored as soon as the TRT engine is on
aisrc8; bench34 subset continues in parallel. Baseline on sub20: v8tw-r B 96.68 (10 splits 96.97 ± 0.19), v8tw 96.09.

Deviations from the steps below (decided after step-0 error analysis):
- At the A-tuned threshold v8tw-r errors are 752 bona FA vs 138 spoof misses (clean bona FA 2.95%, noisy bona FA
  7.3%, **echo bona FA 21%**). RTCFake train+dev already hold 40k VoxCPM clips → **step 3 (VoxCPM) dropped**.
- Label-free probe of eval audio: `echo` = a single discrete echo at **62.5 ms (1000 samples @16 kHz, 78% of files)**,
  cepstral gain ~0.26 (CLAD AddEchoes style). Render config `open_echo62` (70% of jobs) pins that delay, gain 0.25–0.8
  (measured after RTC: median 0.21 vs eval 0.26); `open_echovar` (30%) keeps random 30–200 ms, 1–3 echoes.
- Noise bank = RTC-SDD v1 manifest + DEMAND (office, cafeteria, kitchen, field, hallway, traffic; 16 kHz).
- Pool `rtcopen_pool.tsv`: 118,532 renders = RTCFake offline train+dev (bona ×4 = 31k, spoof ×1 = 33k) + external
  zh/en bona 30k / spoof 24k from the v8 index; branch rtc 0.35 / noisy_rtc 0.65 (noise prob 0.8, echo prob 0.45).
- `/data/rtc_sdd_experiments/codec_build` had been deleted → SILK SDK, RNNoise, DeepFilterNet3 rebuilt with the
  RTC-SDD scripts (same pinned versions).
- Mix per label: spoof 50% v8 / 35% rtcopen / 10% v8tw-r rtc / 5% PA; bona 40 / 35 / 10 / 5 / 10% LibriTTS.
  Init v8tw-r averaged_top3, LR 1e-5, 10k steps, top-3 averaging.

## Protocol (user 2026-12-15)
- **Single model, no fusion / ensemble / TTA** at inference. Open condition: any extra data generation,
  augmentation, simulation allowed (external speech, generated spoof, RTC simulation).
- Start checkpoint: **v8tw-r** (`/home/hungdx/v8_runs/v8tw_r_10k_20261215/checkpoints/averaged_top3.ckpt`).
- RTCFake eval (121,115) split by **speaker** 50/50 (seed 0, `/data/hungdx/v8/eval/rtcfake_ab/split_seed0.tsv`,
  90 A / 91 B speakers): half **A** selects threshold / checkpoint, half **B** is the reported number.
  Eval audio never used for training (no pseudo-labels).
- Metric: Macro-F1 at the chosen threshold, final = 0.3 clean + 0.7 noisy.
- Tool: `python /data/hungdx/v8/eval/rtcfake_ab/rtc_ab.py score <tag> [--seeds 10]` (tag = scores/<tag>.tsv).
- Specialist RTCFake model: bench34 tracked, not gated. Doubao-Seed-TTS2 data not generated (paid API).

## Baseline (step 0, TRT BF16 10 s)
| model | @0 final | B final (thr on A) | B clean | B noisy | thr A | 10 other splits, B final |
|---|---|---|---|---|---|---|
| v8tw | 95.06 | 96.45 | 98.72 | 95.48 | -3.69 | 96.71 ± 0.13 |
| **v8tw-r** | 95.57 | **97.00** | 98.80 | 96.23 | -4.30 | 97.56 ± 0.13 |

The earlier "97.90" came from a one-off unsaved split; split-to-split spread is ~±0.13 (sd), gaps < 0.3 are noise.
Threshold moves to negative margin = model under-calls spoof. Noisy errors at 0: 755 spoof misses vs 47 bona FA.
Misses: VOXCPM 408, Doubao-en 88, IndexTTS2-zh 44, LLaSA-zh 38. Worst cells: echo/en 84.4, rain/en 84.7, keyboard/en 89.7.
RTCFake train/dev contain **no noisy audio**; eval noise = coffee, footsteps, keyboard, office, rain, echo (~3.9k each).

## Lessons carried over from RTC-SDD (closed condition)
- Eval noisy = noise/echo added **before** RTC transmission. Noise added on already-transmitted (online) audio only
  shifted scores toward bona fide → render noisy data as **offline speech + noise/echo → RTC simulator**, not
  online + noise. Noise × RTC interaction is the hard case (noise-before-RTC EER 2.1 vs noise 0.9 / RTC 0.3).
- RTC-aware v1 simulator (`~/code/RTC-SDD/augmentations/rtc`, `configs/augmentation/rtc_aware_v1.yaml`) was the single
  biggest gain; narrowing / "calibrating" the simulator hurt; codec exposure is the factor that matters.
- Apply every channel aug to both labels (else channel = bona shortcut).

## Steps
| # | Step | Detail | ETA |
|---|---|---|---|
| 0 | Eval split + threshold tool | done | — |
| 1 | Eval-matched noise pool | ESC-50 (rain, footsteps, keyboard typing, …) `/data/rtc-sdd-noise/ESC-50`, DEMAND office/cafe `/AISRC6_nvme3/phucdt_data/demand_noise`, MUSAN noise; echo = far-end echo path (delayed, RIR-filtered copy) as in RTC-SDD `noise.py`. SNR range from eval noisy level stats (no labels) | 2 h |
| 2 | Render noisy RTCFake pool | RTCFake train+dev **offline** (both labels) → noise/echo (6 types) → RTC-aware v1 simulator → 16 kHz FLAC, ~2 renders/file ≈ 160k clips, ~60 GB on /data | 2 h CPU |
| 3 | VoxCPM extra spoof | VoxCPM (local, `/AISRC6_nvme3/hungle/Workspace/VoxCPM`) zh+en voice cloning from RTCFake train/dev bona prompts, ~20k utts → offline pool, then through the step-2 render (clean RTC + noisy RTC) | 3–5 h |
| 4 | Fine-tune from v8tw-r | rehearsal v8 40% / RTCFake clean-RTC 20% / RTCFake noisy-RTC 25% / VoxCPM 15%; LR 1e-5, 10k steps, 2×5090 bf16; fast val includes RTCFake dev rendered noisy | 1.5 h |
| 5 | Eval | RTCFake A/B (aisrc8 GPU 0), bench34 SUBSET=1 for tracking | 1 h |

Total ≈ 10–12 h. Optional round 2 (only if step 5 < 99): target worst cells (echo/en, rain/en) with heavier
sampling / more English bona sources through the same render; re-check Doubao-en misses.

## Results (2026-12-15, v8tw-rn averaged top-3, TRT BF16 10 s, RTCFake sub20 = 24,222 utts)
| model | @0 final | B final | B clean | B noisy | 10 splits B final | errors @thrA (sub20) |
|---|---|---|---|---|---|---|
| v8tw | 95.03 | 96.09 | 98.92 | 94.87 | 96.52 ± 0.21 | |
| v8tw-r | 95.37 | 96.68 | 98.73 | 95.81 | 96.97 ± 0.19 | 189 |
| **v8tw-rn** | 96.05 | **97.46** | 99.19 | 96.71 | **97.62 ± 0.16** | 137 |
- Clean bona FA 3.05% → 1.86%; noisy rain/keyboard bona FA 8.3/7.6% → 4.2/4.2%.
- **Echo bona FA unchanged: 19.8% → 18.2% (22/121)** — eval-matched 62.5 ms echo render did not fix it; open item.
- Echo diagnosis (`rtcfake_ab/echo_err.py`, `offline_echo_stats.py`, `echo_ablation_build.py`):
  - Offline (pre-RTC) RTCFake echo files = CLAD AddEchoes, fixed delay 1000 samples, **gain 0.50** (all 80 bona probed);
    after real RTC the cepstral gain reads ~0.26.
  - Echo errors are not explained by gain/lag/duration; spread over 83/173 speakers; the same speakers' clean bona FA 5%.
  - Ablation on 600 clean-online eval bona (diagnostic only): FA 3.0% → **22.5%** (v8tw-r) / 1.7% → **18.7%** (v8tw-rn)
    just by adding y = x + 0.5·x[n−1000] digitally — the echo itself triggers "spoof", not the platform processing.
  - Bias predates the RTC work: echo bona FA v7w 49.9%, v8tw 23.3%, v8tw-r 21.3%. Likely source: replay = spoof policy
    (v8 index: echofake 30k spoof, replaydf 18k spoof, ASV19 PA) → echo/reverb learned as a spoof cue. Only ~5% of
    v8tw-rn training draws carried a 62.5 ms echo (both labels) — not enough to undo it.
- bench34 SUBSET=1 All 3.13 → 3.24 (Full-utt 3.13 → 3.40: gottingen 4.82 → 6.24, ASV5 8.02 → 8.91, phonemefake
  3.27 → 3.93; Channel 8.23 → 8.00, realcomm 10.86 → 9.44). Files: `/data/hungdx/v8/eval/bench34_sub_v8twrn.txt`,
  scores `/data/hungdx/arena14/trt10s/ood/rtcfake/scores/v8twrn.sub20.tsv`.

## Round 2: v8tw-rn2 (user 2026-12-15: full fine-tune, 3k steps; LoRA deferred)
RUNNING 15:42. Orchestrator `scripts/run_all2.sh` (log `logs/run_all2.log`) → train
`/home/hungdx/v8_runs/v8tw_rn2_3k_20261215` (config `configs/experiment/dec2026/v8tw_rn2.yaml`, init v8tw-rn averaged
top-3) → `chain_fast.sh` TAG=v8twrn2 (log `logs/chain_fast2.log`).
- Echo pool `index/echo_pool.tsv` (55,588, 6 GB, 0 undecodable): digital echo on already-transmitted audio —
  RTCFake online train+dev (bona ×2 = 14.6k, spoof 16k) + external zh/en bona 15k / spoof 10k (replay corpora excluded);
  delay 62.5 ms 60% / U(20, 250) ms, gain U(0.3, 0.7), 1–2 echoes; 50% then through the RTC-SDD rtc branch.
- Mix per label: spoof 50% v8 / 20% echo / 20% rtcopen / 5% rtc / 5% PA; bona 40 / 20 / 20 / 5 / 5 / 10% LibriTTS.
- Watch: RTCFake echo bona FA (target ≪ 18%), replay sets on bench34 (jspaw_pa, remasc, realcomm, unb_telecom).

## Risks
- Eval noise SNR/mixing unknown → noise pool may not match; check per-cell F1 after step 4 and iterate.
- Doubao-Seed-TTS2 (88 noisy misses, en) has no training data source without the paid API.
- Specialist fine-tune may regress bench34 (tracked, not gated).
- Disk: / is 96% (82 GB free) → all renders on /data (228 GB free).
