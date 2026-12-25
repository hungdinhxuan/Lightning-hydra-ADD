#!/bin/bash
# lite12 (296M) -> 100M -> 75M -> small head -> 55.99M, with 4000 distillation steps after the first two cuts.
# usage: prune_chain.sh <lite12.ckpt> <gpu> <work dir>     result: <work dir>/h56.ckpt
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); source "$here/env.sh"
export TEACHER_CKPT=$1; gpu=$2; w=$3; mkdir -p "$w"
prune() { OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$gpu "$PY" -u "$here/obs_prune.py" "$@"; }
short() { STUDENT_CKPT=$2 bash "$here/train.sh" "$1" v9b_lite56_ft "$gpu" trainer.max_steps=4000 model.optimizer.lr=2.5e-5 \
  model.scheduler.num_warmup_steps=200 model.scheduler.num_training_steps=40000 model_averaging=null; }
last() { echo "$RUNS/$1/checkpoints/recovery_step_004000.ckpt"; }
[ -s "$w/cal.pt" ] || STUDENT_CKPT=$TEACHER_CKPT "$PY" "$here/calib_batches.py" "$w/cal.pt" 130
prune blocks "$w/cal.pt" "$TEACHER_CKPT" "$TEACHER_CKPT" 100 "$w/h100.ckpt"
short prune_g100 "$w/h100.ckpt"
prune blocks "$w/cal.pt" "$TEACHER_CKPT" "$(last prune_g100)" 75 "$w/g75.ckpt"
short prune_g75 "$w/g75.ckpt"
prune head "$w/cal.pt" "$TEACHER_CKPT" "$(last prune_g75)" "$w/h75.ckpt"
prune blocks "$w/cal.pt" "$TEACHER_CKPT" "$w/h75.ckpt" 55.99 "$w/h56.ckpt"
