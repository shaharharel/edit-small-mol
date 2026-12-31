#!/bin/bash
set -euo pipefail
base=/mnt/covfout/sarsmith
cd "$base/wave_1231/f18858bbb9"
out=$(cat output_path)
case $(hostname -s) in
ai-gpu-a100) test "$out" = /mnt/aigpu/be/wave_1231/production/A4;;
ai-gpu-a100-b) test "$out" = "$base/wave_1231/production/A5";;
*) exit 77;;
esac
exec 8>"$1/bench.lock"
flock -n 8 || exit 75
while ! test -s "$out/complete.json";do sleep 120;done
exec 9>"$base/codex_gpu.lock"
flock -w 180 9 || exit 75
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test ! -f "$out/timing_v1/finished" || exit 0
export PYTHONPATH=.:src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
model=(/mnt/covfout/sarsmith*/ckpt/OpenDFM__ChemDFM-v2.0-14B)
test ${#model[@]} = 1
exec "$HOME/miniconda3/envs/quris/bin/python" -Bu "$1/v20_bench.py" "$out" "${model[0]}"
