#!/bin/bash
set -euo pipefail
d=$1
lane=$2
base=/mnt/covfout/sarsmith
cd "$base/wave_1231/f18858bbb9"
export HF_HUB_OFFLINE=1 PYTHONPATH=.:src OMP_NUM_THREADS=4
model=(/mnt/covfout/sarsmith*/ckpt/OpenDFM__ChemDFM-v2.0-14B)
test ${#model[@]} = 1
exec 8>"$d/owner"
flock -n 8
until test -s "$(cat output_path)/complete.json";do sleep 30;done
if [[ $lane == a ]];then
 arms=(D1)
else
 arms=(C1 C2)
 until test -s "$HOME/wave_1231/frozen-17/F1.exit";do sleep 30;done
fi
for arm in "${arms[@]}"; do
 test ! -f "$d/$arm.exit" || continue
 (
 exec 9>"$base/codex_gpu.lock"
 flock 9
 until test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; do sleep 20;done
 test "$(df -BG --output=avail "$d"|tail -1|tr -dc 0-9)" -ge 6
 (cd "$d"; sha256sum -c SHA256SUMS)
 rc=0
 "$HOME/miniconda3/envs/quris/bin/python" -Bu "$d/dev17.py" "${model[0]}" "$arm" >>"$d/$arm.log" 2>&1 || rc=$?
 echo "$rc" >"$d/$arm.exit"
 )
done
