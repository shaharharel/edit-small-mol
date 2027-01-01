#!/bin/bash
set -eu
root=$HOME/wave_1231
cd /mnt/covfout/sarsmith/wave_1231/f18858bbb9
export PYTHONPATH=.:src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
model=(/mnt/covfout/sarsmith*/ckpt/OpenDFM__ChemDFM-v2.0-14B)
test ${#model[@]} = 1
for arm in D3 D4; do
 d=$root/dev19-${arm,,}a
 (
 exec 9>/mnt/covfout/sarsmith/codex_gpu.lock
 flock 9
 test ! -s "$d/review.exit" || exit 0
 test "$(cat "$d/$arm.exit")" = 0 || exit 0
 test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
 rc=0
 "$HOME/miniconda3/envs/quris/bin/python" -Bu "$root/qa19.py" "$d" "$arm" "${model[0]}" >"$d/review.$$.log" 2>&1 || rc=$?
 echo $$ >"$d/review.pid"
 echo "$rc" >"$d/review.exit"
 )
done
