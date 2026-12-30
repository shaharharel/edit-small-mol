#!/bin/bash
set -euo pipefail
umask 077
cd /mnt/covfout/sarsmith
exec 9>codex_gpu.lock
flock -n 9
task=$1 rank=$2
[[ $rank == 8 || $rank == 32 ]]
export PYTHONPATH="$PWD/final1229/src" SARSMITH_FINAL_CONTENT=1
py=$HOME/miniconda3/envs/quris/bin/python
data=$PWD/final1229/production
model=$PWD/ckpt/OpenDFM__ChemDFM-v2.0-14B
if [[ $(hostname -s) == ai-gpu-a100 ]]; then model=/mnt/covfout/sarsmith_e1/ckpt/OpenDFM__ChemDFM-v2.0-14B; fi
sampler=final_rotation
case $task in
 M3-R|M5-S) panel=HS;;
 M1|M3-M) panel=Complete;;
 M5-H) panel=H;task=P-H;sampler=reasoning_cap1;;
 *) exit 2;;
esac
(cd "$data"; sha256sum -c SHA256SUMS)
test -s "$model/config.json"
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
store=$(df -Pk "$HOME" "$PWD" | awk 'NR>1{print $4,$6}'|sort -nr|head -1|awk '{print $2}')
if [[ $store == / ]]; then store=$HOME; else store=$PWD; fi
[[ $(df -Pk "$store"|awk 'END{print $4}') -gt 7340032 ]]
rd=$store/final1229_$1
mkdir "$rd"
echo "$rd" >"final1229/$1.run"
"$py" -u -m sarsmith_model.cli train --model "$model" --tasks "$task" --arms "$task" --records "$data/${panel}_train.jsonl" --monitor "$data/${panel}_validation.jsonl" --train-diagnostic "$data/${panel}_diag.jsonl" --run-dir "$rd" --epochs 5 --accum 16 --sampler "$sampler" --rank "$rank" --alpha "$((2*rank))" --dropout 0.05 --buffer-best --save-every 1200 --patience-epochs 1.0 --eval-every 10 --lr 3e-5 --seed 20261222 >"$rd/train.out" 2>"$rd/train.err"
test -s "$rd/early_stopping.json"
test -s "$rd/train_$task.json"
echo COMPLETE
