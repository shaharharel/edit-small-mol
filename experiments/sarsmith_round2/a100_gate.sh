#!/bin/bash
set -euo pipefail
d=$1
arm=$2
base=/mnt/covfout/sarsmith
cd "$base/wave_1231/f18858bbb9"
exec 8>"$d/worker.lock"
flock -n 8 || exit 75
echo $$ > "$d/pid"
test -s "$(cat output_path)/complete.json"
exec 9>"$base/codex_gpu.lock"
flock -w 7200 9 || exit 75
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export PYTHONPATH=.:src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
model=(/mnt/covfout/sarsmith*/ckpt/OpenDFM__ChemDFM-v2.0-14B)
test ${#model[@]} = 1
exec "$HOME/miniconda3/envs/quris/bin/python" -Bu "$d/a100_gate.py" "$d" "$arm" "${model[0]}"
