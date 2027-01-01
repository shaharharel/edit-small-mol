#!/bin/bash
set -eu
d=$1
root=/mnt/covfout/sarsmith
cd "$root/wave_1231/f18858bbb9"
until test -s "$(cat output_path)/complete.json";do sleep 15;done
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 PYTHONPATH=.:src
model=(/mnt/covfout/sarsmith*/ckpt/OpenDFM__ChemDFM-v2.0-14B)
test ${#model[@]} = 1
for a in F1 F4 F5; do
 test ! -e "$d/$a.exit" || continue
 (
 exec 9>"$root/codex_gpu.lock"
 flock 9
 test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" || exit 75
 rc=0
 "$HOME/miniconda3/envs/quris/bin/python" -Bu "$d/frozen_wave.py" "$d" "$a" "${model[0]}" pilot >"$d/$a.log" 2>&1 || rc=$?
 echo "$rc" >"$d/$a.exit"
 )
done
