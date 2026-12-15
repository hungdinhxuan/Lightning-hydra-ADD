# v6.0.0 pre-training readiness report (2026-12-02)

Scope: HF XLS-R 300M + MaskedConformerTCM, bucketed full-length WebDataset pipeline, 2×RTX 5090
DDP (aisrc7), registry development v6.0.0 checked against evaluation v6.0.0.
Worktree: `~/code/Lightning-hydra-ADD-dec2026` (branch `feat/dec2026-large-scale-training`), **all
changes uncommitted**.

## Verdict

**Ready to launch after the v6.0.0 export finishes and passes `check_dataset.py`**, with three
pre-launch actions (section 6). The pipeline was verified end to end on real GPUs:

- training, fast and full validation, best and recovery checkpoints, crash and resume, and top-k
  averaging were run with DDP on v5.0.0 shards;
- distributed correctness has unit tests: gradients, metrics and padding invariance;
- the dataset checker is ready for v6.0.0.

Test suite (`.venv-dec2026`): **149 passed, 3 skipped**. 4 legacy test files fail at collection
because this env has no fairseq or speechbrain. That predates this work and is unrelated.

## 1. GPU end-to-end validation (aisrc7, v5.0.0 train shards, real XLS-R, compile, full aug)

| check | result |
|---|---|
| run 1: steps 0→650, then killed (simulated crash) | full validation at step 600: val/macro_eer 0.0768, acc 0.888 |
| run 2: resume from `last.ckpt` (step 600) in the same run dir | "Restored all states"; LR schedule continued; no recompiles |
| recovery checkpoints | step 900 and 1200 (full state); `last.ckpt` is a symlink to the newest |
| best checkpoints (full validation only) | `best_step_000600`, `best_step_001200` |
| fast validation, step 900 (383 utts, 10 cells) | macro_eer 0.0918, pooled 0.114, acc 0.872 |
| full validation, step 1200 (1,343 utts, 10 cells) | **macro_eer 0.081**, pooled 0.083, acc 0.917, bona_acc 0.920, spoof_acc 0.912 |
| `n_duplicate_keys` in gathered validation | 0 (no rank double-counting) |
| top-k averaging | `averaged_top2.ckpt` written by rank 0 in about 3 s; the process exited cleanly |
| compile | 1 training graph, 0 graph breaks, 0 recompiles after warmup |
| steady state (run 2, steps 1000–1200) | **271–294 ms/step, 1,520–1,650 audio-s/s** (baseline 1,551), data_wait_frac 0.35, padding ratio 0.07, 20.1 GB peak memory |
| aug mix (sampling_counts.json) | 7 methods at 7,292–7,617 each (uniform) |

Earlier windows were slower (650–950 ms/step, data_wait_frac up to 0.75). Two causes overlapped:

- the CPU test suite was running at the same time;
- shard streams were warming after the restart.

When the host was quiet, data loading kept up. Watch `perf/data_wait_frac` during the first hour
of production: values that stay above 0.5 mean data-bound.

## 2. Bugs found and fixed

| # | bug | impact | fix |
|---|---|---|---|
| B1 | Validation crop used a random start | Validation metrics were noisy, so best-checkpoint selection was partly random | Head crop at validation (`_crop(random_start=False)`) |
| B2 | Checkpoints were `save_weights_only` | **Resume was impossible**: no optimizer, scheduler or loop state | Separate recovery checkpoint (full state, every 5k steps, top 2, `save_last: link`) |
| B3 | Averaging globbed `epoch_*` (nothing matched for step-named checkpoints) and took the last files by name, not the best | Averaging silently did nothing, or picked the wrong checkpoints | Averages `best_k_models` sorted by monitored score; runs on rank 0, CPU, float tensors only, then broadcasts the path |
| B4 | No EER metric; selection used val loss or acc | Checkpoints were not selected on the target metric | `src/utils/eer.py`: pooled, macro per (corpus, label) cell, and per-cell EER |
| B5 | **DDP deadlock**: a rank with zero validation batches plus `broadcast_buffers=True` | Training hangs forever (reproduced with a gloo test) | `broadcast_buffers=False`; the datamodule refuses to start with fewer val shards than ranks |
| B6 | Host-clustered v6 shards (aisrc6 is 100% MLS bona; aisrc4 is voxceleb1 and spoofceleb only) | Batches are single-corpus for long stretches; some corpora are starved early | `shard_interleave: 8` (RandomMix of 8 resampled streams per worker). Batches holding both bona corpora went from 4% to 57.5% |
| B7 | Validation ran through the compiled graph | Recompiles for no-grad mode and for B=1 remainder batches (1–3 min each); the other rank waited at the next collective | Validation runs eager; training stays compiled |
| B8 | `last.ckpt` was a second full 3.8 GB copy | Doubled checkpoint disk use | `save_last: link` |
| B9 | The p0 config had `limit_val_batches: 300` | Full validation was not full | v6 config uses `1.0` |
| B10 | Virtual epoch was 5,000 batches | Every boundary reopens all worker streams (shard reopen and bucket refill stall) | `train_epoch_batches: 1e9`; training is sized by `max_steps` |

## 3. Behavioral changes and justification

All are opt-in through the new `dec2026` configs. The legacy fairseq and MDT path is unchanged,
except for `train.py` averaging (B3), which was broken for every config.

- **`collate_padded` now returns a 5-tuple** `(wav, lengths, labels, keys, meta)`.
  - meta carries per-sample corpus, aug and cropped flags, plus bucketer counters.
  - Why: per-corpus EER and sampling telemetry need them.
  - The module reads `batch[0..3]` positionally, so old 4-tuple consumers still work.
- **`decode_sample` adds `corpus`** (group → `dec2026_<x>` → `core:<raw_path[2]>`).
- **The augment map tags `sample["aug"]`.** Telemetry only; augmentation output is unchanged.
- **Validation: eager forward, head crop, per-sample records gathered across ranks.**
  - Metrics are computed once on the full gathered set and logged with `sync_dist=False`.
  - Why: EER is not decomposable, so averaging per-rank EERs would be wrong.
  - Test: the 2-rank gathered result equals the single-process result.
- **Validation schedule** (`ValidationSchedule`):
  - every 5k steps: fast validation (`val_fast/*`, fixed stratified subset, monitoring only);
  - every 20k steps: full validation (`val/*`). This drives best checkpoints and early stopping.
  - Why: dev is about 200k+ utterances, too slow to run every 5k steps.
- **Best checkpoint**: monitor `val/macro_eer` (min), top 5, weights only, full validations only.
- **Early stopping**: patience 3 full checks, a stop is held until step 40k, fast validations are
  ignored.
- **Recovery checkpoint**: every 5k steps, full state, keep the 2 newest; `last.ckpt` is a symlink.
- **Averaging**: top 5 by `val/macro_eer` after training, saved as `averaged_top5.ckpt`.
- **Telemetry callback** (`TrainingTelemetry`):
  - `perf/*`: step_ms, data_wait, audio and padded s/s, padding_ratio, GPU memory and utilisation;
  - `train/grad_norm` (before clipping);
  - `sampling/*`: bona fraction, crop and drop fractions, corpus and aug mix;
  - `compile/*`: graphs, breaks, recompiles, with a warning on new graphs after warmup;
  - `sampling_counts.json` written at the end.
  - Cost: one grad-norm reduction per log step.
- **Run manifest**, written by rank 0 into the run directory:
  - `run_manifest.json`: git commit, branch, dirty flag, hashes of untracked files, dataset
    version and spec sha, seeds, environment, resolved config;
  - `git_diff.patch` and `pip_freeze.txt`.
- **`faulthandler` on SIGUSR1**: `kill -USR1 <pid>` dumps all Python stacks. py-spy is blocked
  on the lab hosts.
- **Env lock**: added `nvidia-ml-py==13.615.71` so `torch.cuda.utilization()` works. No other
  lock changes.

Unchanged on purpose:

- architecture;
- optimizer default (AdamW);
- loss;
- bucketing policy (50:50 labels per bucket);
- augmentation set and probabilities;
- LR schedule;
- bf16 precision;
- compile on the training path.

## 4. Correctness audit (P1)

| item | status | evidence |
|---|---|---|
| Mask propagation (CNN feature lengths → transformer attention mask → Conformer mask → masked pooling) | OK | `test_gradients_ignore_padding_and_batch_neighbours`: per-sample gradients alone equal those inside a garbage-padded batch (atol 2e-5) |
| Distributed sampling | OK | `use_distributed_sampler: false`. WebDataset `split_by_node` / `split_by_worker` over resampled shards; each rank and worker draws independent streams, so no rank exhausts its data |
| DDP loss normalization | OK, by design (see R1) | Per-rank batch-mean loss, gradients averaged over ranks. Test: DDP gradient equals the mean of per-rank batch-mean gradients |
| Validation aggregation | OK | All-gather of records; duplicate keys counted (0 in e2e); uneven per-rank sizes tested |
| Bucket drops and crops | Measured | `sampling/bucketer_dropped_frac` and `cropped_frac` were 0.0 on v5. Overflow crops into a lower bucket; bucket-0 overflow is dropped and counted |
| Label balance | OK | 50:50 per bucket |
| Duplicates | Train and dev duplicates checked by `check_dataset.py` (raw_sha256) | v5 had 36,652 content duplicates in train (known); v6 to be checked |

## 5. Risks and open decisions

| # | risk | severity | recommendation |
|---|---|---|---|
| R1 | **The loss is weighted by duration, not per sample.** A batch holds about 240 s of audio, so short-utterance batches hold more samples and each sample counts less. On v6 durations, MLS bona gets 2.5× its sample share of the gradient and voxceleb1 0.45×. | medium | **Your decision.** Kept as in the optimized baseline. Watch the per-corpus `val/eer/*` cells; reweight per sample only if long-utterance corpora lag. |
| R2 | `gradient_clip_val: 0.0`. Grad norms of 5–74 were seen in the first 1,200 steps (normal early-training range). | low–medium | Keep 0 to match the baseline. If grad_norm spikes above 100 after warmup, restart with `trainer.gradient_clip_val=1.0` from the last recovery checkpoint. |
| R3 | Data order is not reproducible: WebDataset resampling is seeded from pid, time and urandom. | low | Documented in the run manifest. Model init, aug RNG and selection are seeded; a run-to-run spread of about ±0.1 EER points is expected. |
| R4 | Data-bound windows (data_wait_frac up to 0.75 under concurrent CPU load) | medium | Keep aisrc7 free of other CPU jobs during training. If waits persist, try `data.num_workers=16`; run `scripts/dec2026/bench_bucket_data.py` to compare `shard_interleave` 1 vs 8. |
| R5 | Full-dev validation wall time on v6 is unmeasured (eager, about 200k+ utts) | low | Check the first full validation at step 20k; if it takes more than 30 min, cap dev per cell, as for the fast subset. |
| R6 | Bucketer queue memory: 17 buckets × 2 labels × 256 slots per worker × 12 workers | low | It fit in run 1 and 2 (host RAM OK); monitor RSS in the first hour. |
| R7 | `eer_min_cell` (50) must be ≤ per-cell size of the fast subset; otherwise `val_fast/macro_eer` is NaN (a warning is logged) | low | Build the subset with `--per-cell 400` (cells with fewer than 400 dev utts keep them all; cells below 50 are excluded from macro). |
| R8 | The speaker-overlap check needs a `speaker` column in the manifest | low | WARN only; corpora without speaker IDs are skipped. |

## 6. Blockers before launch

1. **The v6.0.0 export is still running.** .52 / clearml is at 106/260 files (174k rows).
   Remaining steps:
   - carry enrichment for clearml;
   - `finalize_v6_release.py --eval-version v6.0.0`;
   - `make_webdataset --deterministic`;
   - rsync to aisrc7.
2. **`check_dataset.py` must pass on v6.0.0** (commands below); a FAIL exits 1.
3. **Commit the worktree.** About 25 files are uncommitted; the run manifest records the dirty
   state, but a clean commit is needed for provenance.
4. **`ADV_FILTER_BANK` must be set.** The default path `/data/hungdx/asv5_cl/advbank/bank_2c.pt`
   does not exist on aisrc7.

## 7. Recommended production configuration

`configs/experiment/dec2026/v6_hf_xlsr_tcm_bucket.yaml` as committed, with the effective values
below. The architecture, optimizer default, loss, augmentation set and LR schedule are unchanged
(section 3).

**Data**
- v6 train / dev / dev_fast shard lists;
- 17 buckets (1–16 s), `max_batch_seconds` 240 per GPU;
- 12 workers, prefetch 4, `shard_interleave` 8, `train_epoch_batches` 1e9.

**Augmentation**: 7-method uniform mix.

**Model**
- compile on the training path; AdamW (`use_muon: false`);
- warmup 2,000 steps, cosine schedule; bf16;
- `eer_min_cell` 50.

**Trainer**
- 2 GPUs, `DDPStrategy(broadcast_buffers=false)`;
- `max_steps` 140,000 (about 3 passes of 46k steps);
- `val_check_interval` 5,000; `limit_val_batches` 1.0; `gradient_clip_val` 0.

**Validation**: fast every 5k (`val_fast/*`); full every 20k (`val/*`).

**Checkpoints and stopping**
- best: `val/macro_eer` (min), top 5;
- early stopping: patience 3, `min_steps` 40k;
- recovery: every 5k steps, keep 2, `last.ckpt` symlink.

**After training**: average the top 5; `test: false` (score benchmarks separately with the eval
harness).

Expected wall time: about 286 ms/step → about 11 h for 140k steps, plus validation. Early stopping
can end at 40k–100k steps.

**Optimizer ablation (prepared, not run).** Both configs run 40k steps with full validation every
10k, no early stopping and no averaging; they differ only in `use_muon`.

- `experiment=dec2026/v6_ablation_adamw`
- `experiment=dec2026/v6_ablation_muon`

## 8. Commands

```bash
R=/data/hungdx/registry_shards            # shard root on aisrc7
cd ~/code/Lightning-hydra-ADD-dec2026

# 0. active evaluation suite (newest manifest per benchmark, retired ones dropped)
#    -- run in the registry worktree on .18, then rsync the link dir if needed
.venv/bin/python scripts/eval_suite.py --version v6.0.0 \
    --eval-root data/evaluation/manifests --link-dir /data/hungdx/dec2026_addon/eval_root

# 1. fixed stratified fast-validation subset (sidecar pass + byte copy; nice'd, light I/O)
nice .venv-dec2026/bin/python scripts/dec2026/make_val_subset.py \
    --shards $R/data/development/releases/v6.0.0/dev_shards.txt --shard-root $R \
    --out-dir $R/data/development/releases/v6.0.0/dev_fast --per-cell 400 --n-shards 8

# 2. integrity + leakage check (read-only; audio sampling throttled)
nice .venv-dec2026/bin/python scripts/dec2026/check_dataset.py \
    --manifest-dir $R/data/development/manifests/v6.0.0 --shard-root $R \
    --train-shards $R/data/development/releases/v6.0.0/train_shards.txt \
    --dev-shards $R/data/development/releases/v6.0.0/dev_shards.txt \
    --fast-val-shards $R/data/development/releases/v6.0.0/dev_fast/dev_fast_shards.txt \
    --eval-manifest-dir /data/hungdx/dec2026_addon/eval_root \
    --out-dir logs/dataset_check/v6.0.0 --max-mbps 200 --workers 8
#    -> logs/dataset_check/v6.0.0/dataset_check.md ; exit 1 on FAIL

# 3. launch
export DSD_REGISTRY_ROOT=$R CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TELEPHONY_FFMPEG=$HOME/opt/ffmpeg-dl/ffmpeg-7.0.2-amd64-static/ffmpeg
export ADV_FILTER_BANK=/data/hungdx/dec2026_bench/advbank/bank_2c.pt
nohup .venv-dec2026/bin/python src/train.py experiment=dec2026/v6_hf_xlsr_tcm_bucket \
    > logs/v6_train.log 2>&1 &          # logs to csv + W&B (project $WANDB_PROJECT, default CNSL2026)
echo $! > logs/v6_train.pid

# 4. resume after a crash (same run dir, so csv logger and checkpoints continue; the W&B run id is
#    the suffix of <orig_run_dir>/wandb/latest-run -> run-YYYYMMDD_HHMMSS-<id>)
.venv-dec2026/bin/python src/train.py experiment=dec2026/v6_hf_xlsr_tcm_bucket \
    hydra.run.dir=<orig_run_dir> ckpt_path=<orig_run_dir>/checkpoints/last.ckpt \
    logger.wandb.id=<id> +logger.wandb.resume=must

# 5. a rank looks stuck DURING trainer.fit: dump all Python stacks (to that rank's stderr).
#    Only inside fit: Lightning's teardown resets SIGUSR1 to SIG_DFL, so after fit (model
#    averaging, val_avg) the same signal kills the process. Section 10 has a timer-based fallback.
kill -USR1 $(cat logs/v6_train.pid)
```

What to watch in the first hour:

- `perf/data_wait_frac` below 0.5;
- `perf/audio_s_per_s` around 1,500;
- `compile/recompiles` flat after warmup;
- `sampling/bona_frac` around 0.5;
- `sampling/bucketer_dropped_frac` around 0;
- `train/grad_norm` with no sustained spikes;
- the first `val_fast/macro_eer` at step 5k is not NaN.

## 9. Update 2026-12-02 (late): W&B logger + MUSAN noise / RIR reverb

**W&B logger**
- Added `wandb==0.31.2` to `envs/dec2026/requirements.{in,txt}`. Only additions in the lock (wandb plus 7 dependencies); no existing pin changed. The env is synced.
- The v6 experiment uses `override /logger: [csv, wandb]`.
  - csv stays first, so `trainer.log_dir` and `sampling_counts.json` don't move.
  - W&B settings: project `${oc.env:WANDB_PROJECT,CNSL2026}`, group `dec2026-v6.0.0`, `log_model: false` (checkpoints stay local).
  - Ablation arms log as `v6_ablation_adamw` / `v6_ablation_muon`.
- Credentials come from `~/.netrc`. The W&B host is the one configured there.

**MUSAN noise + RIR reverb in the shard pipeline**
- The existing `background_noise_0_25` / `reverb_drywet` can't run on shards. They reload the utterance from a file path, re-walk the corpus directory on every call, and decode whole noise files.
- New in-memory twins in `src/data/components/augwrapper.py` have the same distributions:
  - `background_noise_0_25_shard`: integer SNR U[0,25] dB, random offset, short files tiled.
  - `reverb_drywet_shard`: wet share U[0.2,1.0], RIR aligned on its direct path, output rescaled to the input peak, channel 0, soxr resample.
  - How they work: corpus listed once per worker process, `sf.info` cached, only the needed excerpt is read.
  - Only change to existing code: `ReverbAugmentor.mix_dry_wet` is now a `@staticmethod`. Instance calls are unchanged.
- Corpora, copied to local NVMe with rsync `--bwlimit` 40 MB/s (not read from NFS `/datad` during training):
  - `/data/hungdx/aug_assets/musan` (noise 930 + music 660 files; MUSAN speech excluded, so no bona speech is overlaid on spoof);
  - `/data/hungdx/aug_assets/rirs` (RIRS_NOISES: 60k simulated plus 325 real RIRs from `rir_list`; isotropic noises excluded).
  - Override with `MUSAN_NOISE_PATH` / `RIR_SHARD_PATH`.
- Augmentation mix: 9 methods, uniform. Each method goes from 1/7 to 1/9 of samples.
- CPU cost per clip (single thread, real clips):
  - noise 0.5 ms, reverb 1.8 ms;
  - RawBoostdf 5.5, RawBoost12 38.5, telephony 54.6, asv5_codec 75.8, adv_filter 5.5, adv_filter_asv5_codec 64.0 ms.
  - Mean augmentation cost per sample drops from about 35 to about 27 ms.
- Tests: `tests/test_shard_channel_aug.py` checks:
  - achieved SNR equals the drawn integer and covers 0–25;
  - random excerpt offsets; short-file tiling; silence left untouched;
  - one directory listing per process; missing corpus fails loudly;
  - reverb length, peak and resampling; both methods work through `_make_augment_map` with no file path.
- `scripts/dec2026/bench_bucket_data.py`: fixed for the 5-tuple batch; added `--interleave` and `--aug-from <experiment>`.
- Full suite: **159 passed, 3 skipped**. The 4 legacy collection errors are unchanged.

**GPU smoke run** (2×5090, v5 shards, production config, 600 steps; W&B project `dec2026-smoke`, run `zdkboxxb`)
- Telemetry:
  - steady-state 272–283 ms/step;
  - 1,580–1,650 audio-s/s;
  - data_wait_frac 0.35;
  - 0 recompiles.
- Augmentation: all 9 methods sampled evenly, 5,676–5,935 each (`sampling_counts.json`).
- Validation (not comparable to run 2, which had trained 1,200 steps):
  - full validation at step 600: val/macro_eer 0.0928, pooled 0.0819, acc 0.920;
  - fast validation at step 300: macro_eer 0.129.
- W&B received the metrics: 84 history columns including `val/*`, `val_fast/*`, `perf/*`, `sampling/aug/*_shard`, plus the full resolved config. The run state is `finished`.

## 10. Update 2026-12-03: configuration decisions, correctness audit, pilots

All results below were measured on aisrc7 (2×5090) with v5.0.0 train shards. Each pilot ran 3,000 steps of
the production config. Validation used `dev_pilot` (full, 4,863 utts, 8 cells × ~600) every 1,500 steps and
`dev_fast_pilot` (863 utts) every 500 steps; `eer_min_cell` was 50. W&B project `dec2026-smoke`, group `pilot`.

### 10.1 Bugs found and fixed (all confirmed by a failing test or a GPU reproduction first)

| # | bug | effect | fix | test |
|---|---|---|---|---|
| B1 | `TrainingTelemetry.on_train_end` read `trainer.log_dir` on rank 0 only; that property **broadcasts** | rank 0 ran one extra collective, so every later collective was paired off by one. After fit, rank 1 received the log dir as `averaged_ckpt_path`, and `trainer.validate` deadlocked (rank 0 in `barrier("post_setup")`, rank 1 in the `ModelCheckpoint.setup` broadcast; both GPUs at 100 % spinning). Seen in pilot A (v1) and reproduced in a 60-step run; stacks via `faulthandler.dump_traceback_later` | `log_dir` evaluated on every rank (`src/callbacks/dec2026.py`) | `test_telemetry_train_end_issues_the_same_collectives_on_every_rank`; 60-step 2-GPU run now ends with `val_avg/macro_eer` and rc 0 |
| B2 | Recovery checkpoint saved in `on_train_batch_end`, **before** that step's validation | a resume from `recovery_step_N` lost step N's `best_k_models` / early-stopping score (seen: `best_k_models == []`, ES `best_score = inf`); averaging then used fewer checkpoints | `RecoveryCheckpoint` defers the save to `on_validation_end` when step N is also a validation step | `test_recovery_checkpoint_after_full_validation_carries_its_callback_state` (failed before); GPU: `recovery_step_001500` now holds `{best_step_001500: 0.0345}` and ES best 0.0345 |
| B3 | Custom `worker_init_fn` (thread limits) disabled Lightning's per-rank worker seeding | python / numpy / torch RNG streams in data workers were **identical across ranks**, so both GPUs drew the same augmentation and crop decisions | `_init_worker(worker_id, rank)` calls `pl_worker_init_function` with the rank bound at loader creation | `test_worker_random_streams_differ_across_ranks` |
| B4 | `gradient_clip_val > 0` + fused AdamW raised `RuntimeError: The current optimizer, AdamW, does not allow for gradient clipping because it performs unscaling of gradients internally` | clipping could not be enabled at all | module `configure_gradient_clipping` clips directly when there is no GradScaler (bf16); fp16 keeps Lightning's guard | `test_fused_adamw_with_bf16_clips_gradients` |
| B5 | SIGUSR1 stack dump | works during `fit`; after fit Lightning restores SIG_DFL and the signal **kills** the run (rc 138). Re-registering does not help (CPython skips `sigaction` for a signal it thinks is registered) | documented in section 8 step 5; fallback: a `sitecustomize.py` on `PYTHONPATH` with `faulthandler.dump_traceback_later(N, repeat=True, file=...)` | — |

### 10.2 Configuration decisions

**Gradient clipping (1.0, global norm).** It is enabled, and telemetry logs `train/grad_norm` (pre-clip, window mean),
`train/grad_norm_max`, `train/clip_frac` and `train/nonfinite_grad_steps` (plus a warning on any non-finite norm) every
step without a host sync. Measured pre-clip norms are well above 1:

| pilot | clip | median | p90 | window max | clip_frac | non-finite |
|---|---|---|---|---|---|---|
| A | 1.0 | 19.5 | 23.0 | 103 | 0.990 | 0 |
| B | 1.0 | 18.2 | 21.9 | 470 | 0.995 | 0 |
| C (batch_mean) | 1.0 | 15.9 | 18.5 | 137 | 0.994 | 0 |
| D | 50 | 14.7 | 16.6 | 98 | 0.007 | 0 |

At 1.0 nearly every step is rescaled to unit norm. Under Adam this is normalised-gradient training: the per-step
gradient magnitude, including how many utterances a step holds, is discarded. Clip 1.0 is stable, but it makes the
loss-normalisation choice below almost irrelevant (A vs C). A threshold that only catches spikes is about 50 (≈3× the
median, above every p90; D fired on 0.7 % of steps and stayed finite).

**Duration-weighted vs utterance-weighted CE.**
- `batch_mean`: each rank averages its batch, DDP averages ranks. Batches hold a fixed 240 s of audio, so a
  batch of short clips holds more utterances. Each utterance weighs about 1/(W·B_bucket), which is
  proportional to its bucket's duration.
  - On v6 train durations this gives MLS bona 2.45× its sample share of the gradient and voxceleb1 0.46×.
  - That overrides the per-corpus quotas.
- `utterance` (new, `model.loss_normalization: utterance`): Σ CE / constant `loss_utterance_norm` (43, the
  expected utterances per GPU batch on the final v6.0.0 train set: 3.55M rows, mean bucket ceiling 5.59 s;
  the pilots used 40, computed before the clearml host was enriched). After DDP's rank average, every utterance in the run weighs
  1/(W·43), whatever its duration, bucket or rank.
  - A per-step global normaliser (Σ/N_step) would still weight steps equally, so only a constant gives
    utterance-level ERM.
  - Dynamic batching and DDP do not change this: ranks with more utterances contribute proportionally more.
- **Interaction with clipping:** with clip 1.0 (99 % of steps), both objectives reduce to "every step has unit norm".
  The utterance weighting only takes effect if clipping is rare.
- Verified by `test_utterance_loss_*` and a gloo DDP gradient test.

**Early stopping:** `min_delta: 0.0005`. EER is a fraction in [0, 1] (`src/utils/eer.py`), so this is 0.05 EER points.

**LR schedule:** `transformers.get_cosine_with_min_lr_schedule_with_warmup`, `min_lr_rate: 0.1`, warmup 2,000.
- `interval: "step"`, so the schedule advances once per optimizer step.
- The floor is 10 % of each param group's own peak, so the frontend keeps its 0.2× scale.
- Tested over 100 steps.
- The horizon is `max_steps` (140k). If early stopping ends the run at 40–100k, the LR there is still
  0.55–0.84 of peak.

### 10.3 Correctness audit

| item | finding |
|---|---|
| BatchNorm / buffers under `broadcast_buffers=false`, `sync_batchnorm=false` | no BatchNorm anywhere (LayerNorm only). The only buffer is `backend.positional_emb`, a constant non-persistent sinusoid table; a test confirms it is unchanged by training. Safe. |
| `pooling=first`, CLS, padding | a class token is prepended and its mask is always True; pooling = `x[:, 0]`. In eval a padded clip scores the same as the clip alone (atol 2e-5). `_FINETUNE_OVERRIDES` sets layerdrop 0 and mask_time_prob 0, so there are no unused parameters. |
| rank / worker shard partitioning | train: `ResampledShards`, seeded per process from pid, time and urandom, so ranks and workers draw independent shard streams (not a partition). Worker RNG was identical across ranks: fixed (B3). Validation uses `split_by_node` + `split_by_worker`, each shard read once; records are gathered with `all_gather_object`; 0 duplicate keys in every pilot (`val/n_duplicate_keys`). |
| global loss normalisation | see 10.2 |
| fast / full validation | `val_fast/*` (fixed subset) and `val/*` (full dev) never share keys; the averaged checkpoint logs `val_avg/*`. The last step always runs full validation. Distributed EER is computed once on the gathered records on every rank (no averaging of per-rank EERs). Pilots logged full validation at 1,500 and 3,000 and `val_avg` after training. |
| checkpoint ordering, callback state, resume | B2 fixed. Pilot A was killed (`kill -9`) 60 s after step 1,500 and resumed from `last.ckpt`: "Restored all states", the W&B run resumed (`irx4p5i3`), training continued to 3,000, and both best checkpoints (1,500 + 3,000) were averaged. The streaming sampler is not resumed (`ResampledShards` has no position); a resume starts a fresh random stream, which is statistically equivalent with replacement sampling. |
| audio shorter than the model minimum | `min_len = max(400, 0.1 s)` = 1,600 samples. Shorter clips are tiled, not dropped, in train and validation; output is finite. v6 train has 6 clips under 0.1 s and 114 under 0.4 s. |
| audio longer than 16 s | train: random 16 s crop; validation: first 16 s. Affects 4.04 % of v6 train and 4.19 % of v6 dev. |
| `eer_min_cell` 50 | on v6 dev, 2 of 34 cells fall below 50: `core:1-phone_large-corpus/bona` (10) and `core:telephony_dec25/bona` (31), 41 utterances in total. They are excluded from **macro** EER but stay in pooled EER and accuracy. Both are telephony bona; their per-cell EER is not reliable at that size anyway, but model selection gets no telephony-bona signal. |

### 10.4 Augmentation

- **Sampling:** one method uniformly per sample, independent of the label (tested, 3,000 draws per label).
  - Measured shares: 9 methods at 10.97–11.24 % each (A/C/D, n ≈ 132k–269k); B with 7 methods at 14.2–14.4 % each.
  - Family exposure with 9 methods: RawBoost 22.2 %, adversarial filter 22.2 %, ASVspoof5 codec 22.2 %, telephony 11.1 %, MUSAN noise 11.1 %, RIR reverb 11.1 %, clean 11.1 %.
- **Stress test** (1,440 real clips, 11,520 calls): 0 exceptions, 0 length changes, 0 non-finite, 0 all-zero outputs.
  - Achieved noise SNR equals the drawn integer in U[0, 25] dB.
  - Reverb output is rescaled to the input peak.
  - Clipping (more than 0.1 % of samples at full scale):
    - adv_filter: 98/1,440 clips, from `np.clip`;
    - noise: 51 clips, low SNR on loud input, the same as the legacy file-based version;
    - input itself: 7 clips.
  - RawBoostdf leaves peaks above 1.0 in 327/1,440 clips. This is pre-existing and not clipped; the float waveform goes to the model as is.
- **Failure handling:**
  - Codec subprocesses retry on a signal crash twice. A real error raises and stops the worker, so a failure is loud.
  - There is **no subprocess timeout**: a hung ffmpeg would stall that worker. This is a risk, not changed.
- **Throughput, data only** (2 loaders × 12 workers, interleave 8, production buckets): 7 methods 1,041 audio-s/s, 9 methods 1,407 audio-s/s (+35 %). Noise and reverb are cheap (0.7 / 4 ms per clip) against codecs (57–75 ms), so they lower the mean cost.
- **Throughput, GPU end to end** (pilots):
  - 9 methods: 275–276 ms/step, 1,614–1,623 audio-s/s;
  - 7 methods (B): 280 ms/step, 1,590 audio-s/s;
  - data_wait 0.33 in both.

### 10.5 Pilot results (3,000 steps, v5 shards, 2 GPUs)

| pilot | change vs A | val/macro_eer 1.5k → 3k | val pooled EER @3k | val acc @3k | val_avg/macro_eer (top-2 average) | val_fast @2.5k |
|---|---|---|---|---|---|---|
| A | candidate: 9 augs, utterance CE, clip 1.0, cosine min_lr 0.1; **killed and resumed at 1.5k** | 0.0345 → 0.0265 | 0.0335 | 0.967 | 0.0282 | 0.0413 |
| B | 7 augs (baseline mix) | 0.0318 → 0.0232 | 0.0284 | 0.972 | 0.0255 | 0.0397 |
| C | `batch_mean` loss | 0.0348 → 0.0222 | 0.0286 | 0.971 | 0.0266 | 0.0350 |
| D | clip 50 | 0.0379 → 0.0235 | 0.0302 | 0.973 | 0.0291 | 0.0402 |

**Reading:**
- All four land within about 0.004 EER of each other. That is the noise level here:
  - binomial σ ≈ 0.003 on about 2,400 bona;
  - data order is not reproducible;
  - A's resume switched to a fresh data stream.
- None of the choices is distinguishable at 3k steps on in-domain dev. MUSAN noise and RIR reverb target
  channel robustness, which this dev set barely contains.
- No arm diverged:
  - 0 non-finite gradients;
  - 0 recompiles;
  - throughput within 2 % across arms.
- The averaged checkpoint was not better than the best single checkpoint in any arm. Averaging only the
  1.5k and 3k checkpoints is not representative of the production top-5 average.

### 10.6 Unresolved risks

1. **Decided (user, 2026-12-03): `gradient_clip_val: 50`.** Clip 1.0 cancelled the utterance weighting (10.2), so 50 is used as a spike guard (clipped 0.7 % of steps in pilot D). Residual risk: 50 is absolute. If grad norms shrink later in training (e.g. a median of about 5), spikes of up to 10× normal pass unclipped. Watch `train/grad_norm_max` and `train/clip_frac`. If spikes persist, resume from the last recovery checkpoint with a threshold of about 3× the then-current median.
2. Codec subprocesses have no timeout (10.4).
3. `adv_filter` and noise saturation on loud clips; RawBoostdf peaks above 1.0.
4. 41 v6 dev utterances (two telephony-bona cells) are outside macro EER (10.3).
5. The data stream is not resumable (fresh resampled stream after a crash).
6. Throughput is data-bound (data_wait ≈ 0.33).
7. The cosine horizon is 140k steps while early stopping can end the run at 40–100k.
8. Full-dev validation time on v6 (≈ 213k utts, eager) is unmeasured.
9. The worktree is uncommitted; the run directory stores `git_diff.patch` and the run manifest records the dirty state.

### 10.7 Final configuration diff (resolved `--cfg job`, before → after this audit)

```diff
 model:
   scheduler:
-    _target_: transformers.get_cosine_schedule_with_warmup
+    _target_: transformers.get_cosine_with_min_lr_schedule_with_warmup
     num_warmup_steps: 2000
     num_training_steps: ${trainer.max_steps}
+    min_lr_rate: 0.1
   eer_min_cell: 50
+  loss_normalization: utterance
+  loss_utterance_norm: 43      # final v6.0.0 train: 240 s / 5.59 s mean bucket ceiling (pilots used 40)
 callbacks:
   recovery_checkpoint:
-    _target_: lightning.pytorch.callbacks.ModelCheckpoint
+    _target_: src.callbacks.dec2026.RecoveryCheckpoint
   early_stopping:
-    min_delta: 0.0
+    min_delta: 0.0005
 trainer:
-  gradient_clip_val: 0.0
+  gradient_clip_val: 50.0      # pilots A-C ran 1.0, D ran 50
+  gradient_clip_algorithm: norm
```

(The W&B logger and the 9-method augmentation mix were added earlier, in section 9.)

**Code changes in this audit:**
- `src/models/xlsr_hf_conformertcm_module.py`: `_loss`, `configure_gradient_clipping`, the `val_<kind>` prefix.
- `src/callbacks/dec2026.py`: gradient telemetry, `RecoveryCheckpoint`, and `log_dir` on every rank.
- `src/data/bucket_datamodule.py`: `_init_worker`.
- `src/train.py`: full-dev validation of the averaged checkpoint (`val_avg/*`).
- Tests: `tests/test_dec2026_audit.py` (new), plus additions to the `lifecycle`, `distributed`, `configs` and `bucket_datamodule` tests.

Full suite: **174 passed, 3 skipped, 0 failed**. The 4 legacy collection errors (fairseq / speechbrain not installed in this env) are unchanged.

### 10.8 v6.0.0 release and production launch (2026-12-03)

**Release build** (`scratchpad/pipeline_v6/run_v6_pipeline.sh`):
- `carry_enrichment` → `finalize_v6_release.py --eval-version v6.0.0` → per-host `make_webdataset --deterministic`, 4 hosts, the plan split into contiguous `(raw_sha256, utt_id)` slices → pulled to aisrc7 `/data/hungdx/registry_shards/v6.0.0`.
- Finalize took 3,825,566 selected rows in. It dropped 6,044 eval-leakage rows and 58,057 byte-identical duplicates (29,824 of them inside cnceleb2).
- Result: train 3,550,276 rows / 5,286 h; dev 211,189 / 358 h.
- Shards: train 325, dev 36, `dev_fast` 8 (11,912 utts, 34 cells, 400 per cell). Total size about 370 GB; 0 shard failures.
- Incident: when the .52 export and enrichment session ended (kernel 6.17), the kernel's cgroup-writeback inode switching spawned more than 3,000 `inode_switch_wbs` kworkers and pushed load above 2,800 for about 13 minutes. The clearml shard job was stopped during that window and rerun afterwards with k=4 and `ionice`. The other hosts (kernels 6.8 / 6.14) were unaffected.

**`check_dataset.py`: PASS**
- Manifest valid; 0 overlap with the 10 active evaluation manifests (2.64M hashes, by sha and path).
- Shards match the manifest exactly; 5,000 sampled files decode correctly.
- WARN:
  - 2.9 % of rows are longer than 16 s;
  - train/dev speaker overlap in 6 corpora (speechfake 758, codecfake_xie 327, echofake 111, vctk 108, aishell3 103, mls 3 speakers), so dev EER is optimistic in those cells;
  - shard purity: 29/325 train shards are ≥90 % one corpus (covered by interleave 8);
  - 6/5,000 sampled files clipped, 5/5,000 near-silent.

**Launch:** 2026-12-03 11:25 on aisrc7 (2×5090).
- Command: `src/train.py experiment=dec2026/v6_hf_xlsr_tcm_bucket`.
- Run dir: `logs/train/runs/2026-12-03_11-25-09`.
- W&B: `CNSL2026/0lffft30`.
- Git: base 5fbf01f plus an uncommitted diff (stored in the run dir).
- Final config: clip 50, utterance CE norm 43, cosine `min_lr_rate` 0.1, ES `min_delta` 0.0005, 9 augmentation methods.
- Steady state in the first 1,600 steps: 285–300 ms/step, about 1,530 audio-s/s, data_wait 0.36, 42–46 utts per GPU batch, grad norm about 18 with clip_frac 0.06 during warmup, 0 non-finite gradients.

### 10.9 Mid-run change at step 60k: cell-balanced selection metric, no early stopping (2026-12-03, user: option B)

**What the full validations showed:**

| | 20k | 40k | 60k |
|---|---|---|---|
| `val/macro_eer` (full dev) | 0.0069 | 0.0071 | 0.0074 |
| `val/pooled_eer` | 0.0083 | 0.0115 | 0.0127 |
| `val/spoof_acc` | 0.9925 | 0.9848 | 0.9789 |

Over the same span, `val_fast/macro_eer` kept falling: 0.0069 at 30k, 0.0049 at 55k. Early stopping was at wait=2, so it would have ended the run at 80k and selected the 20k checkpoint.

**Cause: the metric definition.** Each cell is scored against *all* samples of the opposite label.
- v6.0.0 full dev spoofs are 33 % FEB, **31 % MLAAD_v6** and 14 % April_Synthesizers.
- `core:MLAAD_v6/spoof` regressed from 0.0077 to 0.0269. Because it dominates the spoof pool, every bona cell regressed on full dev with it (`vctk/bona`: 0.0072 → 0.0174 on full dev vs 0.0077 on `dev_fast`).
- `dev_fast` (400 per cell) dilutes MLAAD_v6 to 400 of about 6k spoofs, so it did not show the regression.
- The metric therefore did not deliver its stated intent ("every corpus counts equally").

**Change** (resumed from `recovery_step_060000` at 16:57, same run dir and W&B run):
- `src/utils/eer.py`: `eer()` takes optional per-sample weights. `macro_eer()` additionally returns `macro_eer_bal`, `pooled_eer_bal` and `eer_bal/<corpus>/<label>`. In those, the opposite-label pool gives every cell with ≥ `eer_min_cell` samples equal total weight (1/n per sample; smaller cells get 0). The unbalanced keys are unchanged. Tests are in `tests/test_eer.py`.
- Config:
  - `callbacks.early_stopping: null`;
  - `model_checkpoint.monitor: val/macro_eer_bal`;
  - `save_top_k: -1` (every full validation kept).
  - Post-training averaging (top 5) now ranks by `macro_eer_bal`. Only full validations from 80k onward carry that key.
- **Pending:** score `best_step_020000/040000/060000` on full dev with the balanced metric after training, so all seven full validations are compared on the same metric.
- **Separately:** MLAAD_v6 regressing is a real effect worth tracking. MLAAD v6 is 3.5 % of train spoofs; the large new corpora may be crowding it out.

### 10.10 Production run result (finished 2026-12-03 23:55, 140k steps)

All rows are full dev (v6.0.0, 211,189 utts, 31 cells). The 20k, 40k and 60k rows were re-scored afterwards with `scripts/dec2026/rescore_full_dev.py`, which uses the same validation path; it reproduces the logged `macro_eer` exactly.

| checkpoint | macro_eer_bal | macro_eer | pooled_eer_bal | pooled_eer | acc | bona / spoof acc | MLAAD_v6/spoof EER |
|---|---|---|---|---|---|---|---|
| 20k | 0.0079 | 0.0069 | 0.0109 | 0.0083 | 0.992 | 0.991 / 0.993 | 0.0077 |
| 40k | 0.0063 | 0.0071 | 0.0088 | 0.0115 | 0.989 | 0.994 / 0.985 | 0.0233 |
| 60k | 0.0056 | 0.0074 | 0.0077 | 0.0127 | 0.987 | 0.997 / 0.979 | 0.0269 |
| 80k | 0.0042 | 0.0051 | 0.0054 | 0.0084 | 0.992 | 0.998 / 0.987 | 0.0175 |
| 100k | 0.0038 | 0.0056 | 0.0049 | 0.0102 | 0.990 | 0.998 / 0.982 | 0.0221 |
| 120k | 0.0038 | 0.0059 | 0.0051 | 0.0107 | 0.990 | 0.998 / 0.984 | 0.0249 |
| 140k | 0.0035 | 0.0054 | 0.0045 | 0.0097 | 0.991 | 0.998 / 0.985 | 0.0221 |
| **averaged (80k + 100k + 120k + 140k)** | **0.0034** | 0.0052 | 0.0045 | 0.0091 | 0.991 | 0.998 / 0.985 | 0.0205 |

**Reading:**
- `macro_eer_bal` improves at every full validation and flattens from 100k.
- The plain `macro_eer` peaks at 20k–60k only because MLAAD_v6 dominates the dev spoof pool.
- In hindsight, early stopping on plain `macro_eer` would **not** have stopped at 80k (80k scored 0.0051 < 0.0064). The 40–60k rise was transient, so the prediction made at 60k was wrong. What the change did buy: a cell-balanced selection metric and a kept checkpoint at every full validation.
- Persistent issues:
  - MLAAD_v6/spoof EER stays at 0.02–0.027 after 40k.
  - Spoof accuracy at threshold 0 sits about 1.3 pp below bona accuracy, so the decision threshold has drifted toward bona; calibrate the threshold on dev before deployment.
- **Model to score on the frozen evaluation suite:** `checkpoints/averaged_top5.ckpt` (it averaged 4 checkpoints, because only 80k onward carry the balanced metric). Single-checkpoint fallback: `best_step_140000.ckpt`.
- Throughput over the run: 283–290 ms/step, data_wait 0.36, 0 non-finite gradients, clip_frac 0–6 %. Wall time 12.5 h, including the 60k restart.
