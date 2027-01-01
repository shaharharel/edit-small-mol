#!/bin/bash
#SBATCH --account=ug_chechik
#SBATCH --partition=RTX6000-4h,A100-4h,L40s-4h,generic-48G
#SBATCH --gres=gpu:1
#SBATCH --time=03:55:00
#SBATCH --signal=B:USR1@900
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --requeue
set -euo pipefail
base=/private/chechik-lab/harelsh2/wave_1231
branch=$base/strict-v1
id=$1
[[ $id =~ ^B[1-4]$ ]]
cd "$branch"
sha256sum -c release.sha256
test -f production/$id/lineage.json
test ! -f production/$id/complete.json
test "$(df -BG --output=avail .|tail -1|tr -dc 0-9)" -gt 32
cd "$base/f18858bbb9"
export PYTHONPATH=vendor:.:src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
"$HOME/envs/sarsmith-v1/bin/python" -Bu "$branch/strict_wave.py" --model "$base/../models/ChemDFM-v2.0-14B-b3b1d21" --root "$base/input" --name "$id" --out "$branch/production/$id" &
pid=$!
trap 'kill -USR1 "$pid" 2>/dev/null || true' USR1 TERM
while true;do
 rc=0
 wait "$pid" || rc=$?
 if ! kill -0 "$pid" 2>/dev/null;then break;fi
done
if [[ $rc == 75 && ${SLURM_RESTART_COUNT:-0} -lt 12 ]];then
 scontrol requeue "$SLURM_JOB_ID"
else
 exit "$rc"
fi
