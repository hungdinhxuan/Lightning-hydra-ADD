# Machine-specific paths of the v9b-lite scripts; source it after exporting what differs. Values below = aisrc8.
export LITE_HOME=${LITE_HOME:-/home/hungdx/v9b_lite}                   # index/, assets/, hf/ (HF cache), venv/
export RUNS=${RUNS:-/data/hungdx/v9b_lite_runs}                        # run directories
export BACKUP=${BACKUP:-/NAS2_backup/hungdx/v9b_lite}                  # checkpoint mirror
export PY=${PY:-$LITE_HOME/venv/bin/python}                            # training environment
export TRT_PY=${TRT_PY:-/data/hungdx/add_trt_eval/venv/bin/python}     # tensorrt + onnxruntime environment
export ONNX_PATH=${ONNX_PATH-$LITE_HOME/pyonnx:$RUNS/pyort}                 # onnx + onnxruntime for $PY; empty if installed there
export BENCH_LIST=${BENCH_LIST:-/data/hungdx/pellav3/all.tsv}          # key<TAB>path of the bench34 subset
export GATE_LIST=${GATE_LIST:-$LITE_HOME/eval/dry.tsv}                 # ~8k clips of the parity gate
export REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export HF_HUB_CACHE=${HF_HUB_CACHE:-$LITE_HOME/hf} HF_HUB_OFFLINE=1 WANDB_CONSOLE=off OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export V8_INDEX_DIR=${V8_INDEX_DIR:-$LITE_HOME/index} TELEPHONY_FFMPEG=${TELEPHONY_FFMPEG:-$LITE_HOME/assets/ffmpeg}
export ADV_FILTER_BANK=${ADV_FILTER_BANK:-$LITE_HOME/assets/bank_2c.pt}
A=$LITE_HOME/assets/aug_assets
export MUSAN_NOISE_PATH=${MUSAN_NOISE_PATH:-$A/musan} RIR_SHARD_PATH=${RIR_SHARD_PATH:-$A/rirs}
export MUSAN_SPEECH_BANK=${MUSAN_SPEECH_BANK:-$A/musan_speech_bank.npy}
