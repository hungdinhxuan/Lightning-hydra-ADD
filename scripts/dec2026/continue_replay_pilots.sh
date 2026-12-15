#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
out="${1:?pilot output directory}"
control_pid=$(cat "$out/control.pid")
while ps -p "$control_pid" -o stat= | rg -q '^[^Z]'; do
  sleep 15
done
test -s "$out/control/checkpoints/best_step_004000.ckpt"
test -s "$out/train.tsv"
export HF_HUB_OFFLINE=1

if [[ ! -s "$out/replay/checkpoints/best_step_004000.ckpt" ]]; then
  for pid_file in "$out/replay.pid" "$out/replay-resume.pid"; do
    if [[ -s "$pid_file" ]] && ps -p "$(cat "$pid_file")" -o stat= | rg -q '^[^Z]'; then
      echo "Replay is already running. PID $(cat "$pid_file")" >&2
      exit 1
    fi
  done
  args=()
  suffix=
  recovery="$out/replay/checkpoints/last.ckpt"
  if [[ -s "$recovery" ]]; then
    args=(init_weights=null "ckpt_path=$(readlink -f "$recovery")")
    suffix=-resume
  fi
  bash scripts/dec2026/run_replay_pilot.sh replay "$out/replay" "${args[@]}" >> "$out/replay$suffix.log" 2>&1 &
  replay_pid=$!
  printf '%s\n' "$replay_pid" > "$out/replay$suffix.pid"
  wait "$replay_pid"
fi
test -s "$out/replay/checkpoints/best_step_004000.ckpt"

bash scripts/dec2026/eval_replay_pilots.sh "$out" control 0 > "$out/benchmarks/control.log" 2>&1 &
control_eval=$!
bash scripts/dec2026/eval_replay_pilots.sh "$out" replay 1 > "$out/benchmarks/replay.log" 2>&1 &
replay_eval=$!
status=0
wait "$control_eval" || status=$?
wait "$replay_eval" || status=$?
if (( status != 0 )); then
  exit "$status"
fi
.venv-dec2026/bin/python scripts/dec2026/report_replay_pilots.py "$out" > "$out/report.tmp"
mv "$out/report.tmp" "$out/report.md"
date -Is > "$out/completed.txt"
