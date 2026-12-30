#!/bin/bash
set -euo pipefail
root=/mnt/covfout/sarsmith
cd "$root"
exec 9>codex_gpu.lock
flock -n 9
export PYTHONPATH="$root/src/codex1243/src"
py=$HOME/miniconda3/envs/quris/bin/python
cap=$1; label=$2; seed=$3; shift 3
rd=$root/$label
model=$root/ckpt/OpenDFM__ChemDFM-v2.0-14B
if [[ $(hostname -s) == ai-gpu-a100 ]];then
 model=/mnt/covfout/sarsmith_e1/ckpt/OpenDFM__ChemDFM-v2.0-14B
 mountpoint -q /mnt/aigpu
 primary=/mnt/aigpu/be
else
 primary=$root
fi
# Keep the original placement when space permits. No existing path is reused.
free_kib() { df -Pk "$1" | awk 'END {print $4}'; }
if (( $(free_kib "$primary") < 14680064 )); then
 [[ $(free_kib "$HOME") -ge 14680064 ]]
 primary="$HOME"
fi
if [[ $primary == "$root" ]]; then
 mkdir "$rd"
else
 store=$primary/sarsmith_$label
 mkdir -m 700 "$store"
 ln -sT "$store" "$rd"
fi
[[ $(df -Pk "$rd"/|awk 'END{print $4}') -gt 13000000 ]]
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
[[ $(sha256sum panels/m5h_train_v1__HISTORICAL_SAFE.jsonl|cut -c1-16) == 9bf3751e5e9bc6a1 ]]
task=$1
shift
[[ "$task" == M1 || "$task" == M3-M ]]
[[ $(sha256sum panels/matched_core_train_v2_scoped__HISTORICAL_SAFE.jsonl|cut -c1-16) == dad618c8784aa13a ]]
[[ $(sha256sum panels/monitor_only_v3.jsonl|cut -c1-16) == d3c1750940e8385c ]]
"$py" -u -m sarsmith_model.cli train --model "$model" --tasks "$task" --arms "$task" --records "$root/panels/matched_core_train_v2_scoped__HISTORICAL_SAFE.jsonl" --monitor "$root/panels/monitor_only_v3.jsonl" --run-dir "$rd" --epochs 5 --accum 16 --sampler "$cap" --rank 32 --alpha 64 --dropout 0.05 --buffer-best --save-every 1200 --patience-epochs 1.0 --eval-every 10 --lr 3e-5 --seed "$seed" "$@" >"$rd/train.out" 2>"$rd/train.err"
test -s "$rd/early_stopping.json"
echo DONE
