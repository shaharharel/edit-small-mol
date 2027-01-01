#!/bin/bash
# Run behind current owners, never race an active shard.
set -euo pipefail
h=$1
w=$HOME/wave_1231
if [[ $h == a ]]; then w=/mnt/aigpu/be/wave_1231; fi
cd /mnt/covfout/sarsmith/wave_1231/f18858bbb9
exec 8>"$w/successors.lock"
flock -n 8 || exit 0
export PYTHONPATH=.:src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
model=(/mnt/covfout/sarsmith*/ckpt/OpenDFM__ChemDFM-v2.0-14B)
test ${#model[@]} = 1
run_stage(){
 local label=$1
 shift
 test ! -s "$w/$label.exit" || return 0
 (
 exec 9>/mnt/covfout/sarsmith/codex_gpu.lock
 flock 9
 test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
 rc=0
 "$HOME/miniconda3/envs/quris/bin/python" -Bu "$@" "${model[0]}" >>"$w/$label.log" 2>&1 || rc=$?
 echo "$rc" >"$w/$label.exit"
 )
}
if [[ $h == b ]]; then
 if [[ ! -s $w/calibration/long-v6/A3/extended.json ]];then
  if ! pgrep -f '^flock .*calibration/long17.py' >/dev/null;then
   run_stage calibration-recovery "$w/calibration/long17.py"
  fi
 fi
 d=$w/d2-replay
 test -f "$d/owned"
 run_stage d2-check "$d/d2-diagnostic/d2_diagnose.py" "$d/dev17"
else
 run_stage c1-audit "$w/discrimination17.py" "$w/qa-03" C1
fi
