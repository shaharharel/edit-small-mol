#!/bin/bash
#SBATCH --partition=RTX6000-4h,A100-4h,L40s-4h,generic-48G
#SBATCH --time=03:55:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
set -euo pipefail
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1
py=$HOME/envs/sarsmith-v1/bin/python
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
rd=$PWD/$ARM
[[ ! -e "$rd" ]] && mkdir "$rd" || exit 79
[[ $(df -Pk .|awk 'END{print $4}') -gt 20971520 ]] || exit 80
nvidia-smi --query-gpu=name,memory.free --format=csv
"$py" -m sarsmith_model.cli train --model /private/chechik-lab/harelsh2/models/ChemDFM-v2.0-14B-b3b1d21 --tasks "$task" --arms "$task" --records "$PWD/$file" --monitor "$PWD/$mon/reasoning_monitor_v$v.jsonl" --run-dir "$rd" "${diag[@]}" --epochs 5 --accum 16 --sampler grouped --rank 32 --alpha 64 --dropout "$drop" --save-every 150 --patience-epochs 1.0 --eval-every 10 --lr 3e-5 --seed 20261222
