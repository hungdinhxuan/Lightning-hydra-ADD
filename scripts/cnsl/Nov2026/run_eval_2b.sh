#!/usr/bin/env bash
# Eval a finished asv5 replay-LoRA run: best ckpt by val/composite -> merged raw state_dict ->
#   (a) balanced 4-lang 20% (same torch/soxr pipeline as the baseline scores), 4 shards on GPU 0
#   (b) ASVspoof5 eval 20% via add-infer TRT FP16 single, 4 shards on GPU 0
# Usage: run_eval_2b.sh RUN_DIR
set -euo pipefail
RUN="$1"; NAME="$(basename "$RUN")${TAG:+_$TAG}"
REPO=~/code/Lightning-hydra-ADD-asv5; PY=$REPO/.venv/bin/python
REL=~/code/Lightning-hydra-ADD/inference_release
BENCH=/data/hungdx/sr_bench_nov2026; ASV=/data/hungdx/asvspoof5_eval_bench
W=/data/hungdx/asv5_cl/eval/$NAME; mkdir -p "$W"
export PATH=$HOME/bin:$PATH XDG_RUNTIME_DIR=/run/user/$(id -u) DOCKER_HOST=unix:///run/user/$(id -u)/docker.sock
export CUDA_VISIBLE_DEVICES=0

# 1. best checkpoint by val/composite
if [ -n "${CKPT:-}" ]; then BEST=$CKPT; else BEST=$($PY - "$RUN" <<'EOF'
import csv, glob, sys
f = glob.glob(f"{sys.argv[1]}/csv/*/metrics.csv")[0]
rows = [r for r in csv.DictReader(open(f)) if r.get("val/composite")]
b = min(rows, key=lambda r: float(r["val/composite"]))
print(f"{sys.argv[1]}/checkpoints/epoch_{int(float(b['epoch'])):03d}.ckpt")
EOF
); fi
echo "best: $BEST" | tee "$W/best.txt"
cd "$REPO" && $PY scripts/export_merged_lora.py --adapter_path "$BEST" \
  --base_ckpt ${BASE_CKPT:-pretrained/May_21_2026_TCM_MDT.pt} --out "$W/merged.pt" 2>&1 | grep -v -i tensorboard

# 2. 4-lang 20%, 4 shards (background)
mkdir -p "$W/4lang"
for s in 0 1 2 3; do
  $PY $BENCH/eval_bench_soxr_model.py --manifest $BENCH/manifest_20pct.csv --output "$W/4lang/shard$s.npz" \
    --model "$W/merged.pt" --shard $s --num-shards 4 --workers 6 > "$W/4lang/shard$s.log" 2>&1 &
done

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
  2>&1 | grep -E "^\[(build|parity)\]" | tail -8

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
wait
cat "$W"/asv5/out*/*_single_output.txt > "$W/asv5/scores.txt"
python3 $ASV/asv5_breakdown.py "$W/asv5/scores.txt" $ASV/meta_20pct.tsv > "$W/asv5_breakdown.md"
$PY $BENCH/compare_4lang.py $BENCH/manifest_20pct.csv $BENCH/scores_soxr_rows.csv "$W/4lang/shard*.npz" > "$W/4lang_compare.txt" 2>&1
echo "EVAL DONE $W"
