#!/bin/bash
set -euo pipefail
root=/mnt/covfout/sarsmith
cd "$root"
exec 9>codex_gpu.lock
flock -n 9
export PYTHONPATH="$root/src/codex1035/src"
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
if [[ $cap == p1 ]]; then
 ARM=$1
 cd "$root/src/codex1035"
 panel=data/covf_v93_panels_historical_safe
mon=data/covf_v93_panels_reasoning_monitor
task=M3-R; drop=0.05; v=2; diag=()
case "$ARM" in
 joint) file=$panel/m5h_train_v1__HISTORICAL_SAFE.jsonl;;
 do10) file=$panel/matched_core_train_v2_scoped__HISTORICAL_SAFE.jsonl; drop=0.10;;
 h025|h050) file=data/covf_v93_m5h_pools/m5h_pool_${ARM#h}__HISTORICAL_SAFE.jsonl; task=P-H; v=1;;
 r010|r025|r050) file=$panel/train_frac${ARM#r}__HISTORICAL_SAFE.jsonl;;
 *) exit 71;;
esac
if [[ $ARM == do10 || $ARM == joint ]];then diag=(--train-diagnostic "$PWD/$mon/TRAIN_DIAGNOSTIC_core_v1.jsonl");fi

 "$py" -u -m sarsmith_model.cli train --model "$model" --tasks "$task" --arms "$task" --records "$PWD/$file" --monitor "$PWD/$mon/reasoning_monitor_v$v.jsonl" --run-dir "$rd" "${diag[@]}" --epochs 5 --accum 16 --sampler grouped --rank 32 --alpha 64 --dropout "$drop" --buffer-best --save-every 1200 --patience-epochs 1.0 --eval-every 10 --lr 3e-5 --seed "$seed" >"$rd/train.out" 2>"$rd/train.err"
else
 "$py" -u -m sarsmith_model.cli train --model "$model" --tasks P-H --arms P-H --records "$root/panels/m5h_train_v1__HISTORICAL_SAFE.jsonl" --monitor "$root/panels/reasoning_monitor_v1.jsonl" --train-diagnostic "$root/panels/TRAIN_DIAGNOSTIC_core_v1.jsonl" --run-dir "$rd" --epochs 5 --accum 16 --sampler "$cap" --rank 32 --alpha 64 --dropout 0.05 --buffer-best --save-every 200 --patience-epochs 1.0 --eval-every 10 --lr 3e-5 --seed "$seed" "$@" >"$rd/train.out" 2>"$rd/train.err"
fi
test -s "$rd/early_stopping.json"
echo DONE
