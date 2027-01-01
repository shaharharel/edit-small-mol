#!/bin/bash
set -eu
cd /mnt/covfout/sarsmith/wave_1231/f18858bbb9
export PYTHONPATH=.:src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
model=(/mnt/covfout/sarsmith*/ckpt/OpenDFM__ChemDFM-v2.0-14B)
test ${#model[@]} = 1
d=$HOME/wave_1231/calibration
exec 9>/mnt/covfout/sarsmith/codex_gpu.lock
flock 9
test ! -s "$d/expand19.exit" || exit 0
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
rc=0
"$HOME/miniconda3/envs/quris/bin/python" -Bu "$d/expand19.py" "${model[0]}" >>"$d/expand19.log" 2>&1 || rc=$?
echo $rc >"$d/expand19.exit"
