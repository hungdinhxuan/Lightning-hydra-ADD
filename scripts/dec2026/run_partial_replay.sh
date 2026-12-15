#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
out="${1:?output directory}"
previous="${2:?output directory from 40/40/20}"
py=.venv-dec2026/bin/python
export HF_HUB_OFFLINE=1
export V6_PILOT_INIT="$previous/replay/checkpoints/best_step_004000.ckpt"
export V6_PILOT_INDEX="$previous/train.tsv"
mkdir -p "$out"/{dev_scores,test_scores}
for split in train dev; do
  while [[ ! -f "$out/official/$split.ready" ]]; do
    copy_pid=$(cat "$out/official/copy-$split.pid")
    if ! ps -p "$copy_pid" -o stat= | rg -q '^[^Z]'; then
      echo "Official PartialSpoof $split copy failed" >&2
      exit 1
    fi
    sleep 10
  done
done
"$py" scripts/dec2026/prepare_partial_replay.py "$out/official" "$out" --eval-meta logs/bench_partialspoof/meta.tsv
bash scripts/dec2026/run_replay_pilot.sh partial "$out/repair" > "$out/train.log" 2>&1 &
pid=$!
printf '%s\n' "$pid" > "$out/train.pid"
wait "$pid"

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
score() {
  local gpu="$1" ckpt="$2" listing="$3" result="$4"
  shift 4
  "$py" scripts/dec2026/score_list.py --device "cuda:$gpu" --ckpt "$ckpt" --list "$listing" --out "$result" --workers 8 "$@"
}
dev_score() {
  local gpu="$1" step="$2" ckpt="$V6_PILOT_INIT"
  if [[ "$step" != base ]]; then ckpt="$out/repair/checkpoints/best_step_$step.ckpt"; fi
  score "$gpu" "$ckpt" "$out/partial_dev.tsv" "$out/dev_scores/$step.partial_dev.tsv"
  score "$gpu" "$ckpt" "$out/short_dev.tsv" "$out/dev_scores/$step.short_dev.tsv"
  score "$gpu" "$ckpt" "$out/chinese_dev.tsv" "$out/dev_scores/$step.chinese_dev.tsv" --sim8k
}
( dev_score 0 base && dev_score 0 001000 ) > "$out/dev0.log" 2>&1 &
dev0=$!
( dev_score 1 000500 && dev_score 1 001500 ) > "$out/dev1.log" 2>&1 &
dev1=$!
wait "$dev0"
wait "$dev1"
step=$("$py" scripts/dec2026/report_partial_replay.py dev --out "$out")
ckpt="$out/repair/checkpoints/best_step_$step.ckpt"
score 0 "$ckpt" "$previous/benchmarks/chinese.tsv" "$out/test_scores/chinese.tsv" --sim8k > "$out/test0.log" 2>&1 &
test0=$!
(
  score 1 "$ckpt" logs/bench_ultrashort/lists/full.tsv "$out/test_scores/short.tsv"
  score 1 "$ckpt" logs/bench_partialspoof/list.tsv "$out/test_scores/partial.tsv"
) > "$out/test1.log" 2>&1 &
test1=$!
wait "$test0"
wait "$test1"
"$py" scripts/dec2026/report_partial_replay.py test --out "$out" --previous "$previous" > "$out/report.tmp"
mv "$out/report.tmp" "$out/report.md"
date -Is > "$out/completed.txt"
