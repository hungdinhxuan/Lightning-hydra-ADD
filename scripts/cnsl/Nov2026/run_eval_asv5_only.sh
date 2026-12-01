#!/usr/bin/env bash
# ASVspoof5-only eval of an already merged model dir W (holds merged.pt). Usage: run_eval_asv5_only.sh W
set -euo pipefail
W="$1"; REL=~/code/Lightning-hydra-ADD/inference_release; ASV=/data/hungdx/asvspoof5_eval_bench
export PATH=$HOME/bin:$PATH XDG_RUNTIME_DIR=/run/user/$(id -u) DOCKER_HOST=unix:///run/user/$(id -u)/docker.sock
# 3. ONNX + TRT engine for the merged model
SSL=$REL/models/xlsr2_300m.pt
docker run --rm --device nvidia.com/gpu=0 -v "$W/merged.pt":/models/tcm_mdt.pt:ro -v $SSL:/models/xlsr2_300m.pt:ro \
  -v "$W":/work -v $REL/inference_service:/app/inference_service:ro --entrypoint python add-infer:latest \
  tools/export_onnx.py --model /models/tcm_mdt.pt --ssl /models/xlsr2_300m.pt --output /work/tcm_mdt.onnx --tol 1e-3 \
  2>&1 | grep -v -i -E "warning|tensorboard" | tail -3
docker run --rm --device nvidia.com/gpu=0 -v "$W/merged.pt":/models/tcm_mdt.pt:ro -v $SSL:/models/xlsr2_300m.pt:ro \
  -v "$W":/work -v $REL/inference_service:/app/inference_service:ro --entrypoint python add-infer:latest \
  tools/build_trt.py --onnx /work/tcm_mdt.onnx --output /work/tcm_mdt_fp16.plan --batch-size 128 --duration 4 \
  --single-max-sec 10 --model /models/tcm_mdt.pt --ssl /models/xlsr2_300m.pt \
  > "$W/trt_build.log" 2>&1; grep -E "^\[(build|parity)\]" "$W/trt_build.log" | tail -8

# 4. ASVspoof5 20%, 4 shards
mkdir -p "$W/asv5"
split -n l/4 -d -a 1 $ASV/protocol_20pct.txt "$W/asv5/proto_part"
for s in 0 1 2 3; do
  mkdir -p "$W/asv5/out$s"
  docker run --rm --ipc=host --device nvidia.com/gpu=0 -v "$W":/work:ro -v $REL/inference_service:/app/inference_service:ro \
    -v "$W/asv5":/dataset:ro -v /data/Datasets/ASVspoof5/release_eval/flac_E_eval:/audio:ro -v "$W/asv5/out$s":/out \
    --entrypoint python add-infer:latest run_benchmark.py --dataset /dataset --input /audio \
    --protocol /dataset/proto_part$s --mode single --batch-size 128 --num-workers 8 --device cuda:0 \
    --output-dir /out --gpu-resample --trt-engine /work/tcm_mdt_fp16.plan > "$W/asv5/run$s.log" 2>&1 &
done
wait; sleep 1
cat "$W"/asv5/out*/*_single_output.txt > "$W/asv5/scores.txt"
python3 $ASV/asv5_breakdown.py "$W/asv5/scores.txt" $ASV/meta_20pct.tsv > "$W/asv5_breakdown.md"
echo "EVAL DONE $W"
