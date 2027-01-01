#!/bin/bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
cd /mnt/covfout/sarsmith/wave_1231/f18858bbb9
export PYTHONPATH=.:src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
[[ "$1" == D3 || "$1" == D4 ]]
exec 9>/mnt/covfout/sarsmith/codex_gpu.lock
flock 9
test ! -s "$d/$1.exit" || exit 0
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
(cd "$d"; sha256sum --quiet -c code.sha256)
model=(/mnt/covfout/sarsmith*/ckpt/OpenDFM__ChemDFM-v2.0-14B)
test ${#model[@]} = 1
rc=0
"$HOME/miniconda3/envs/quris/bin/python" -Bu "$d/dev17.py" "${model[0]}" "$1" >>"$d/$1.log" 2>&1 || rc=$?
echo $rc >"$d/$1.exit"
exit $rc
