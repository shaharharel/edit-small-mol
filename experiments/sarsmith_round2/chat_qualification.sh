#!/usr/bin/env bash
# A100 qualification. Input release and tokenizer metadata are pinned before running.
set -euo pipefail
w=$(cd "$(dirname "$0")" && pwd)
method=${1:?molopt or qwen}
weights=${2:?path to original pinned HF snapshot}
stage=${3:-preflight}
[[ "$method" == molopt || "$method" == qwen ]]
[[ "$weights" = /* ]]
cd /mnt/covfout/sarsmith/wave_1231/f18858bbb9
export PYTHONPATH="$w:$w/src:.:src" OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
if [[ "$stage" == pilot ]];then
    exec 9>/mnt/covfout/sarsmith/codex_gpu.lock
    flock 9
else
    export CUDA_VISIBLE_DEVICES=""
fi
exec "$HOME/miniconda3/envs/quris/bin/python" -Bu "$w/chat_pilot.py" "$w" "$weights" "$method" "$stage"
