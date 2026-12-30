#!/bin/bash
set -euo pipefail
root=/mnt/covfout/sarsmith
cd "$root"
exec 9>codex_gpu.lock
flock -n 9
export PYTHONPATH="$root/src/codex0959/src"
py=$HOME/miniconda3/envs/quris/bin/python
cap=$1; label=$2; seed=$3; shift 3
rd=$root/$label
model=$root/ckpt/OpenDFM__ChemDFM-v2.0-14B
if [[ $(hostname -s) == ai-gpu-a100 ]];then
 model=/mnt/covfout/sarsmith_e1/ckpt/OpenDFM__ChemDFM-v2.0-14B
 mountpoint -q /mnt/aigpu
 store=/mnt/aigpu/be/sarsmith_$label
 mkdir "$store"
 ln -sT "$store" "$rd"
else mkdir "$rd";fi
[[ $(df -Pk "$rd"/|awk 'END{print $4}') -gt 24000000 ]]
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
[[ $(sha256sum panels/m5h_train_v1__HISTORICAL_SAFE.jsonl|cut -c1-16) == 9bf3751e5e9bc6a1 ]]
"$py" -u -m sarsmith_model.cli train --model "$model" --tasks P-H --arms P-H --records "$root/panels/m5h_train_v1__HISTORICAL_SAFE.jsonl" --monitor "$root/panels/reasoning_monitor_v1.jsonl" --train-diagnostic "$root/panels/TRAIN_DIAGNOSTIC_core_v1.jsonl" --run-dir "$rd" --epochs 5 --accum 16 --sampler "$cap" --rank 32 --alpha 64 --dropout 0.05 --save-every 150 --patience-epochs 1.0 --eval-every 10 --lr 3e-5 --seed "$seed" "$@" >"$rd/train.out" 2>"$rd/train.err"
test -s "$rd/early_stopping.json"
echo DONE
