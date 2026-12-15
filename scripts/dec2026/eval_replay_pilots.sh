#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
out="${1:?pilot output directory}"
arm="${2:?control or replay}"
gpu="${3:?CUDA device index}"
bench="$out/benchmarks"
ckpt="$out/$arm/checkpoints/best_step_004000.ckpt"
py=.venv-dec2026/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
score() {
  "$py" scripts/dec2026/score_list.py --ckpt "$ckpt" --device "cuda:$gpu" --workers 8 "$@"
}
score --list "$bench/chinese.tsv" --out "$bench/$arm.chinese.tsv" --sim8k
score --list "$bench/asv5.tsv" --out "$bench/$arm.asv5.tsv"
score --list logs/bench_ultrashort/lists/full.tsv --out "$bench/$arm.ultrashort.tsv"
score --list logs/bench_partialspoof/list.tsv --out "$bench/$arm.partialspoof.tsv"
score --list logs/bench_heldout/list_local_base.tsv --out "$bench/$arm.heldout.tsv"
score --list "$bench/calibration.tsv" --out "$bench/$arm.calibration.tsv"
if [[ "$arm" == control ]]; then
  ckpt="${V6_PILOT_INIT:-$PWD/logs/train/runs/2026-12-03_11-25-09/checkpoints/averaged_top5.ckpt}"
  score --list "$bench/calibration.tsv" --out "$bench/v6.calibration.tsv"
fi
