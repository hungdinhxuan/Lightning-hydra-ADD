#!/bin/bash
# Train / distil one student and mirror its checkpoints. usage:
#   TEACHER_CKPT=.. [STUDENT_CKPT=..] train.sh <run> <experiment> <gpu[,gpu]> [hydra overrides...]
# Detach it:  setsid nohup bash train.sh ... > $RUNS/<run>.chain.log 2>&1 < /dev/null &
# RAM: one rank with data.num_workers=12 takes ~32 GB (three loaders); use 6-8 for more than one GPU.
set -euo pipefail
source "$(dirname "$0")/env.sh"
run=$1; exp=$2; gpus=$3; shift 3
IFS=, read -ra g <<< "$gpus"; n=${#g[@]}; if [ "$n" -gt 1 ]; then s=ddp; else s=auto; fi
out=$RUNS/$run; mkdir -p "$out" "$RUNS/tmp"; export TMPDIR=$RUNS/tmp   # Lightning writes checkpoints to TMPDIR first
cd "$REPO"
CUDA_VISIBLE_DEVICES=$gpus "$PY" src/train.py "experiment=dec2026/$exp" "paths.output_dir=$out" "trainer.devices=$n" "trainer.strategy=$s" \
  logger=csv "$@" > "$out.log.$(date +%Y%m%d_%H%M%S)" 2>&1 < /dev/null &
pid=$!; echo $pid > "$out.pid"
mirror() { mkdir -p "$BACKUP"; ionice -c3 nice -n 19 rsync -rlt "$out" "$out".log.* "$BACKUP/" || echo "backup failed"; }
while kill -0 $pid 2>/dev/null; do for _ in $(seq 180); do kill -0 $pid 2>/dev/null || break; sleep 10; done; mirror; done
wait $pid; echo "TRAIN END $(date '+%F %T')"
