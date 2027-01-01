#!/bin/bash
set -euo pipefail
d=$1
a=$2
root=/mnt/covfout/sarsmith
cd "$root/wave_1231/f18858bbb9"
exec 9>"$root/codex_gpu.lock"
flock -n 9 || exit 75
test -s "$(cat output_path)/complete.json"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test -s "$d/owner"
echo $$ > "$d/pid"
export PYTHONPATH=.:src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
model=(/mnt/covfout/sarsmith*/ckpt/OpenDFM__ChemDFM-v2.0-14B)
test ${#model[@]} = 1
py=$HOME/miniconda3/envs/quris/bin/python
if [[ $a == B4 ]];then
 exec "$py" -Bu "$d/strict_wave.py" --model "${model[0]}" --root "$d/input" --name B4 --out "$d/strict-v1/production/B4"
fi
export SLURM_JOB_ID="gcp-$(hostname -s)-$a"
exec "$py" -Bu "$d/validation20.py" "$d" "$a" "${model[0]}"
