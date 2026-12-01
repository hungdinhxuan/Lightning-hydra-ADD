#!/usr/bin/env bash
# Score the three datasets with one TRT plan. Usage: run_model.sh MODEL_TAG GPU
set -uo pipefail
W=/home/hungdx/eval_ep0_dec01; REL=/home/hungdx/code/Lightning-hydra-ADD/inference_release
M="$1"; G="$2"
declare -A IN=([gottingen]=$W/data/gottingen/Gottingen_2026_eval_subset [acmccs_eval]=/data/mdt_paper/DSD-Corpus-ACMCCS [kipot_eval]=$W/data/kipot)
for ds in gottingen acmccs_eval kipot_eval; do
  O=$W/out/$M/$ds; mkdir -p $O
  date; echo "== $M $ds"
  docker run --rm --ipc=host --gpus device=$G --user "$(id -u):$(id -g)" -v $W/models_$M:/work:ro \
    -v $REL/inference_service:/app/inference_service:ro -v $W/protocols:/proto:ro -v ${IN[$ds]}:/audio:ro -v $O:/out \
    --entrypoint python add-infer:latest run_benchmark.py --dataset /proto --input /audio --protocol /proto/${ds/acmccs_eval/acmccs_eval}.txt \
    --mode single --batch-size 128 --num-workers 12 --device cuda:0 --output-dir /out --gpu-resample \
    --trt-engine /work/tcm_mdt_fp16.plan > $O/run.log 2>&1
  echo "exit $?"; grep -E "EER|ROC-AUC" $O/run.log | tail -2
done
date; touch $W/out/$M.DONE
