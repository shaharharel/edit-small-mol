#!/bin/bash
set -euo pipefail
base=/mnt/covfout/sarsmith
exec 9>"$base/codex_gpu.lock"
flock -n 9 || exit 75
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
case $(hostname -s) in
ai-gpu-a100) id=A4; storage=/mnt/aigpu/be; mountpoint -q /mnt/aigpu;;
ai-gpu-a100-b) id=A5; storage=$base;;
*) exit 77;;
esac
export PYTHONPATH=.:src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
out="$storage/wave_1231/production/$id"
mkdir -p "$out"
model=(/mnt/covfout/sarsmith*/ckpt/OpenDFM__ChemDFM-v2.0-14B)
test ${#model[@]} = 1
echo "$out" > output_path
echo $$ > worker.pid
exec "$HOME/miniconda3/envs/quris/bin/python" -u experiments/sarsmith_round2/train.py --mode production --name "$id" --model "${model[0]}" --root ../input --out "$out"
