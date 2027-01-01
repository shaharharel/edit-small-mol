#!/bin/bash
set -eu
w=/mnt/aigpu/be/wave_1231
cd /mnt/covfout/sarsmith/wave_1231/f18858bbb9
export PYTHONPATH=.:src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
model=(/mnt/covfout/sarsmith*/ckpt/OpenDFM__ChemDFM-v2.0-14B)
test ${#model[@]} = 1
exec 9>/mnt/covfout/sarsmith/codex_gpu.lock
flock 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
for arm in A6 A5;do
 ck=$w/flex/A6/production/A6/best.pt
 if [[ $arm == A5 ]];then ck=$w/a5-intervention19.pt;fi
 rc=0
 "$HOME/miniconda3/envs/quris/bin/python" -Bu "$w/intervene19.py" "$arm" "$ck" "${model[0]}" >>"$w/$arm.intervention.log" 2>&1 || rc=$?
 echo "$rc" >"$w/$arm.intervention.exit"
done
