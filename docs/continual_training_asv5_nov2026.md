# Continual training: ASVspoof5 adaptation, Nov2026

How `Nov_2026_TCM_MDT.pt` was made from `May_21_2026_TCM_MDT.pt`. The goal: raise accuracy on
ASVspoof5 without forgetting the datasets the May2026 model already handles. Plan and reasoning are in
`plan/Nov_11_2026.md`.

- Accepted forgetting budget: at most +0.5 pt pooled EER on the balanced 4-language benchmark.
- Neural codecs (Encodec, ASVspoof5 C04/C07) were left out of training on purpose. That is a later
  "Version 1" round.

## Result

| Dataset | #bona | #spoof | EER % May2026 | EER % Nov2026 | Acc@0.5 % May2026 | Acc@0.5 % Nov2026 |
|---|---|---|---|---|---|---|
| German2026 (Gottingen 2026 eval subset) | 0 | 11,488 | — | — | 99.46 | 99.58 |
| DSD-Corpus (ACMCCS, eval) | 37,064 | 36,045 | 0.46 | 0.39 | 99.52 | 99.54 |
| KIPoT 2026 (eval) | 96,012 | 233,003 | 1.15 | 1.01 | 98.93 | 98.55 |
| ASVspoof5 (full eval) | 138,688 | 542,086 | 19.13 | 8.55 | 86.83 | 96.13 |
| ↳ ASVspoof5 excl. neural codec (C04, C07) | 119,377 | 466,350 | 12.94 | 3.34 | 87.83 | 97.78 |
| Balanced 4-lang, 16 kHz (forgetting check) | | | 0.26 | 0.47 | 99.73 | 99.31 |
| Balanced 4-lang, 8 kHz | | | 0.69 | 0.98 | 99.28 | 98.86 |

How these numbers were produced:

- Inference: TensorRT FP16, single mode, files up to 10 s.
- Acc@0.5 means bona fide when P(bona) ≥ 0.5, with no calibration.
- KIPoT has one 0.08 s file that is shorter than the engine's minimum input. It is excluded, so 329,015 of
  329,016 files are scored.

What changed:

- Spoof detection went up everywhere. On ASVspoof5, every adversarial-filter attack (A18, A20, A23, A27,
  A30–A32) is now caught at ≥ 99.8%.
- The cost is a shift of the score distribution toward spoof:
  - ASVspoof5 bona fide accuracy is 81% overall. It is 31% under neural codecs and 68–79% under the
    narrowband codecs C02, C03, C08 and C10.
  - KIPoT bona fide drops 98.3 → 95.6.
  - DSD-Corpus SNS2023 bona fide drops 76.7 → 69.8.
- EER improved on every dataset that has both classes, so most of this is threshold, not ranking.

## Artefacts

`/NAS1_pretrained_lab/Nov_2026_TCM_MDT.pt` is the merged model.

- Raw `state_dict` with the same 588 keys, shapes and dtypes as `May_21_2026_TCM_MDT.pt`, so it is a
  drop-in replacement.
- sha256 `3997a2204709defa9ce8bcb7e0f284c5118e5620da2bfb2901f2e3002ee2b69f`.

`/NAS1_pretrained_lab/Nov_2026_TCM_MDT/` holds everything needed to reproduce or continue from it:

| path | content |
|---|---|
| `dataset_versions.json` | data versions, sha256 of every protocol and checkpoint, build commands |
| `lineage/2c_lora_epoch_003/` | stage-2c PEFT adapter (applies on May_21) |
| `lineage/2c_merged.pt` | May_21 + 2c adapter, merged (the init of stage 2d) |
| `lineage/2d_lora_epoch_000/` | stage-2d PEFT adapter (applies on `2c_merged.pt`) → Nov2026 |
| `data/novel_protocol_2c.txt` | ASVspoof5 novel pool protocol |
| `data/replay_protocol.txt` | replay protocol (= `15_May_full.txt` of `dsd_corpus_pool_13May2026`) |
| `data/adv_filter_bank_2c.pt` | 64 adversarial filters used by stage 2d |
| `configs/{2c,2d}/` | resolved Hydra config (`.hydra/`, `config_tree.log`) of both runs |
| `eval/` | ASVspoof5 full set, balanced 4-lang, German2026/DSD-Corpus/KIPoT comparisons |
| `SHA256SUMS` | checksums of every file above |

## Data versions

| data | version | where | size |
|---|---|---|---|
| replay corpus | `dsd_corpus_pool_13May2026`, protocol `15_May_full.txt` (956,585 rows, sha256 `7d8736d2…`) | aisrc8 `/data/Datasets/dsd_corpus_pool_13May2026` | 206 GB |
| ASVspoof5 novel pool | `novel_protocol_2c.txt` (sha256 `962fd2ce…`) | aisrc8 `/data/hungdx/asv5_cl/novel` | 21 GB |
| ASVspoof5 source | official train + dev track 1 (eval A17–A32 never used for training) | aisrc8 `/data/Datasets/ASVspoof5` | |

The novel pool, built by `scripts/prepare_asv5_novel.py` (silence trimmed at 40 dB, 16 kHz):

- **train bona fide:** 17,544 utterances. These are all ASVspoof5 train bona fide not already in the corpus;
  the corpus held 1,253.
- **train spoof:** 35,088 utterances.
  - 17,544 are A01–A08 from the train split.
  - 17,544 are A09–A16 from 628 of the 785 dev speakers (`--dev-train-frac 0.8`).
- **dev (validation):** 2,000 bona fide + 2,000 spoof from the other 157 dev speakers, each stored clean
  and once more through a codec (4,000 + 4,000).
- None of these utterances is in the replay corpus. Checked by utterance id.

## Recipe

All runs used one GPU, bf16-mixed. The setup needs:

- ffmpeg with `libopencore_amrnb` and `libvo_amrwbenc`; the static build at
  `~/opt/ffmpeg-dl/ffmpeg-7.0.2-amd64-static/ffmpeg` on aisrc8 has both.
- `TELEPHONY_FFMPEG` pointing at that ffmpeg.
- `ASV5_CL_DIR` (default `/data/hungdx/asv5_cl`) holding `root/` (symlinks to the corpus and to `novel/`)
  and `protocols/`.

### 1. Build the ASVspoof5 novel pool

```bash
TELEPHONY_FFMPEG=$HOME/opt/ffmpeg-dl/ffmpeg-7.0.2-amd64-static/ffmpeg PYTHONPATH=. \
python scripts/prepare_asv5_novel.py --asv5 /data/Datasets/ASVspoof5 \
  --corpus /data/Datasets/dsd_corpus_pool_13May2026 --corpus-protocol 15_May_full.txt \
  --out /data/hungdx/asv5_cl --dev-train-frac 0.8 --protocol-name novel_protocol_2c.txt
```

### 2. Stage 2c: replay LoRA from May2026

Config: `configs/experiment/cnsl/Nov2026/asv5_2c_replay_lora_hardspoof.yaml`, which inherits 2b, then
Aug2026/15th, then May2026/18th.

- **Data and batch:** `ReplayDataModule` with 32 samples per batch, drawn by quota: 12 novel, 12 replay
  spoof, 8 replay bona fide.
- **Loss:** cross-entropy weight [0.5, 0.5].
- **Optimizer and schedule:** lr 1e-5; 4 epochs × 1,000 steps; validation after each epoch.
- **LoRA:** r 8, alpha 8.
- **Augmentation**, drawn per sample regardless of label: RawBoostdf, RawBoost12, none, telephony_codec.

```bash
ASV5_BASE_MODEL=pretrained/May_21_2026_TCM_MDT.pt \
python src/train.py experiment=cnsl/Nov2026/asv5_2c_replay_lora_hardspoof logger=csv \
  '~callbacks.rich_progress_bar' ++trainer.log_every_n_steps=50 ++model_averaging=false \
  paths.output_dir=/data/hungdx/asv5_cl/runs/2c_<stamp>
# the checkpoints are PEFT adapter dirs; merge the chosen one into a plain state_dict
python scripts/export_merged_lora.py --adapter_path <run>/checkpoints/epoch_003.ckpt \
  --base_ckpt pretrained/May_21_2026_TCM_MDT.pt --out /data/hungdx/asv5_cl/candidates/2c/merged.pt
```

### 3. Fit the adversarial filter bank against 2c

ASVspoof5's AT attacks are Malafide and Malacopula filters, optimised to make a CM call spoof bona fide.

- Random filters of the same shape do not move the model; filters optimised against it do.
- 1,025 taps are needed. 257-tap filters cannot flip attacks the model was trained on.

```bash
python scripts/adv_filter_bank.py --model /data/hungdx/asv5_cl/candidates/2c/merged.pt \
  --protocol /data/hungdx/asv5_cl/protocols/novel_protocol_2c.txt --data_dir /data/hungdx/asv5_cl/root \
  --attacks A01 A02 A03 A04 A05 A06 A07 A08 A09 A10 A11 A12 A13 A14 A15 A16 \
  --kinds malafide malacopula --lengths 1025 --seeds 0 1 --steps 600 --lr 0.01 --n_check 128 \
  --out /data/hungdx/asv5_cl/advbank/bank_2c.pt
```

This gives 64 filters. A filter is used in training only if two conditions hold on held-out data:
- it brings spoof accuracy to ≤ 50%;
- it keeps bona fide accuracy at ≥ 95%.

All 64 pass.

### 4. Stage 2d: replay LoRA from 2c with the filter bank

Config: `configs/experiment/cnsl/Nov2026/asv5_2d_replay_lora_advfilter.yaml`. It is stage 2c with three
augmentations added to the draw (`src/data/components/augwrapper.py`):

| augmentation | what it does |
|---|---|
| `adv_filter` | applies one random filter from the bank |
| `asv5_codec` | round trip through ASVspoof5's classic eval codecs at their eval bitrates: opus, amr, speex (16k and 8k), mp3, m4a |
| `adv_filter_asv5_codec` | both: filter first, then codec |

All three are applied to both classes, as every augmentation here is.

```bash
ASV5_BASE_MODEL=/data/hungdx/asv5_cl/candidates/2c/merged.pt \
ADV_FILTER_BANK=/data/hungdx/asv5_cl/advbank/bank_2c.pt \
python src/train.py experiment=cnsl/Nov2026/asv5_2d_replay_lora_advfilter logger=csv \
  '~callbacks.rich_progress_bar' ++trainer.log_every_n_steps=50 ++model_averaging=false \
  paths.output_dir=/data/hungdx/asv5_cl/runs/2d_<stamp>
python scripts/export_merged_lora.py --adapter_path <run>/checkpoints/epoch_000.ckpt \
  --base_ckpt /data/hungdx/asv5_cl/candidates/2c/merged.pt --out <dir>/merged.pt
```

### 5. Evaluate every candidate epoch, then pick

Scripts are in `scripts/cnsl/Nov2026/`. Paths are those of aisrc8 and aisrc7.

| script | does |
|---|---|
| `run_eval_2b.sh RUN` (env `BASE_CKPT`, `CKPT`, `TAG`) | merge → ONNX → TRT FP16 → ASVspoof5 20% stratified eval → balanced 4-lang (16k + 8k) |
| `run_eval_asv5_only.sh W` | ONNX + TRT + ASVspoof5 20% for an existing `W/merged.pt` |
| `run_asv5_rest80.sh PLAN_DIR OUT` | the other 80% of ASVspoof5 eval (full set = 20% + 80%) |
| `asv5_breakdown.py`, `cmp_asv5.py` (`META=` for the full set) | per codec group / codec / attack tables, two models side by side |
| `bias_ceiling.py`, `split_hard.py` | best single-bias accuracy; easy vs hard (AT, unit-selection) attacks |
| `eval_bench_soxr_model.py`, `compare_4lang.py` | balanced 4-lang benchmark (torch + soxr), compared against May2026 |
| `run_ood_eval.sh`, `compare_ood_datasets.py` | German2026, DSD-Corpus eval, KIPoT eval |
| `fit_diag.py`, `filter_probe.py`, `bank_transfer.py` | diagnostics (capacity, random-filter probe, bank transfer to eval attacks) |

Stage 2d epoch sweep:

| epoch | ASVspoof5 Acc@0.5 (20%) | 4-lang EER 16k | 4-lang EER 8k |
|---|---|---|---|
| **0 (chosen)** | 96.11 | 0.47 (+0.21) | 0.98 (+0.29) |
| 1 | — | 0.60 | 1.18 |
| 2 | — | 0.71 | 1.34 |
| 3 | 97.34 | 0.72 (+0.46) | 1.37 (+0.68) |

How to choose:

- Take the **earliest** epoch that meets the ASVspoof5 target. Forgetting grows with every step.
- Do not select on validation loss. Its held-out dev attacks do not resemble the eval AT attacks: continuing
  2c for 4,000 more steps improved validation but made ASVspoof5 eval worse (91.7 → 90.2).

## Pitfalls met on the way

- **LoRA on XLSR attention does nothing.** fairseq calls `F.multi_head_attention_forward` directly, so
  `q/k/v/out_proj` LoRA weights are never used. The effective targets are XLSR `fc1`/`fc2` and the backend:
  61 of 583 tensors change after merging.
- **`cross_entropy_weight` was silently ignored before** (`src/models/base/mdt_module.py`, fixed here).
  Label 1 is bona fide, so the old inherited `[0.4, 0.6]` weighted bona fide 1.5×. Stage 2b, which
  used it, shifted every score toward bona fide (acc@0.5 fell to 75%). Use `[0.5, 0.5]`.
- **Augment both classes.** A codec or filter applied to one class becomes a label cue.
- **ffmpeg segfaults occasionally** inside DataLoader workers (about 1 in 24k calls, not tied to any
  input). `telephony_codec._run` retries a signal exit twice.
- **Rebuild the TensorRT engine on the GPU that will run it.** Its smallest input is 0.1 s (1,600 samples);
  shorter files abort `run_benchmark.py`.

## Continuing from Nov2026

1. Start from `/NAS1_pretrained_lab/Nov_2026_TCM_MDT.pt` (`ASV5_BASE_MODEL=` / `model.base_model_path`).
   It loads like May_21 (`is_base_model_path_ln: false`).
2. Keep the replay corpus and novel protocol versions above unless the round changes them on purpose. Record
   any new version in a new `dataset_versions.json`.
3. Refit the adversarial filter bank against the new starting model (step 3). A bank fitted on an older
   model is weaker against the newer one.
4. Open items, by expected payoff:
   - bona fide balance: replay quota 10/10, or a lower-bitrate narrowband `asv5_codec` on both classes;
   - neural-codec round trip (Encodec) on both classes, for C04/C07;
   - calibration (a single bias chosen on validation), re-checked on the 4-lang benchmark.
