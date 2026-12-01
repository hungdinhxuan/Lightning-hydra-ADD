#!/usr/bin/env bash
# Score ASVspoof5 eval files outside the 20% subset with a TRT plan. Usage: run_asv5_rest80.sh PLAN_DIR OUT
# PLAN_DIR holds tcm_mdt_fp16.plan. OUT gets scores_rest80.txt.
set -euo pipefail
P="$1"; O="$2"; REL=~/code/Lightning-hydra-ADD/inference_release; ASV=/data/hungdx/asvspoof5_eval_bench
export PATH=$HOME/bin:$PATH XDG_RUNTIME_DIR=/run/user/$(id -u) DOCKER_HOST=unix:///run/user/$(id -u)/docker.sock
mkdir -p "$O"
split -n l/4 -d -a 1 $ASV/protocol_rest80.txt "$O/proto_part"
for s in 0 1 2 3; do
  mkdir -p "$O/out$s"
  docker run --rm --ipc=host --device nvidia.com/gpu=0 -v "$P":/work:ro -v $REL/inference_service:/app/inference_service:ro \
    -v "$O":/dataset:ro -v /data/Datasets/ASVspoof5/release_eval/flac_E_eval:/audio:ro -v "$O/out$s":/out \
    --entrypoint python add-infer:latest run_benchmark.py --dataset /dataset --input /audio \
    --protocol /dataset/proto_part$s --mode single --batch-size 128 --num-workers 8 --device cuda:0 \
    --output-dir /out --gpu-resample --trt-engine /work/tcm_mdt_fp16.plan > "$O/run$s.log" 2>&1 &
done
wait
cat "$O"/out*/*_single_output.txt > "$O/scores_rest80.txt"
wc -l "$O/scores_rest80.txt"
