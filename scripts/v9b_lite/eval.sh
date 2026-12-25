#!/bin/bash
# Checkpoint -> ONNX -> BF16 engine (GPU) and INT8 model (CPU / mobile) -> parity gates -> bench34 subset scores.
# usage: eval.sh <ckpt> <out dir> <gpu> [int8 processes, 0 = GPU engine only]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); source "$here/env.sh"
ckpt=$1; d=$2; gpu=$3; procs=${4:-0}; mkdir -p "$d"; cd "$here"
CUDA_VISIBLE_DEVICES= PYTHONPATH=$ONNX_PATH "$PY" export_onnx.py "$ckpt" "$d/model.onnx"
export CUDA_VISIBLE_DEVICES=$gpu
"$PY" score_torch.py "$ckpt" "$GATE_LIST" "$d/ref32.tsv" --fbank32 & a=$!
"$PY" score_torch.py "$ckpt" "$GATE_LIST" "$d/ref64.tsv" & b=$!
wait $a; wait $b
# The GPU engine keeps the FP32 fbank it was trained with, the CPU models compute an exact one: one reference each.
"$TRT_PY" build_trt.py "$d/model.onnx" "$d/bf16.plan"
"$TRT_PY" score_trt.py "$d/bf16.plan" "$GATE_LIST" "$d/gate_bf16.tsv"; "$PY" gate.py "$d/gate_bf16.tsv" "$d/ref32.tsv"
p=(); for i in 0 1 2 3; do "$TRT_PY" score_trt.py "$d/bf16.plan" "$BENCH_LIST" "$d/bf16_$i.tsv" $i 4 & p+=($!); done
for i in "${p[@]}"; do wait "$i"; done; cat "$d"/bf16_[0-3].tsv > "$d/bench_bf16.tsv"
if [ "$procs" -gt 0 ]; then
  PYTHONPATH=$ONNX_PATH "$PY" quant_int8.py "$d/model.onnx" "$d/model_int8.onnx"
  "$TRT_PY" score_ort.py "$d/model_int8.onnx" latency
  "$TRT_PY" score_ort.py "$d/model_int8.onnx" "$GATE_LIST" "$d/gate_int8.tsv" "$procs"; "$PY" gate.py "$d/gate_int8.tsv" "$d/ref64.tsv"
  nice -n 10 "$TRT_PY" score_ort.py "$d/model_int8.onnx" "$BENCH_LIST" "$d/bench_int8.tsv" "$procs"
fi
