#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
arm="${1:?control, replay or partial}"
out="${2:?absolute output directory}"
shift 2
export DSD_REGISTRY_ROOT="${DSD_REGISTRY_ROOT:-/data/hungdx/registry_shards}"
export V6_PILOT_INIT="${V6_PILOT_INIT:-$PWD/logs/train/runs/2026-12-03_11-25-09/checkpoints/averaged_top5.ckpt}"
export TELEPHONY_FFMPEG="${TELEPHONY_FFMPEG:-$HOME/opt/ffmpeg-dl/ffmpeg-7.0.2-amd64-static/ffmpeg}"
export ADV_FILTER_BANK="${ADV_FILTER_BANK:-/data/hungdx/dec2026_bench/advbank/bank_2c.pt}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
case "$arm" in
  control) experiment=dec2026/v6_replay_pilot ;;
  replay|partial)
    experiment=dec2026/v6_replay_pilot_404020
    if [[ "$arm" == partial ]]; then
      experiment=dec2026/v6_replay_pilot_partial
      export V6_PARTIAL_INDEX="${V6_PARTIAL_INDEX:-$(dirname -- "$out")/partial_train.tsv}"
    fi
    export V6_PILOT_INDEX="${V6_PILOT_INDEX:-$(dirname -- "$out")/train.tsv}"
    ;;
  *) exit 2 ;;
esac
mkdir -p -- "$out"
exec .venv-dec2026/bin/python src/train.py "experiment=$experiment" "paths.output_dir=$out" "$@"
