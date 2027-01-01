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
branch=$base/expansion17/d2-r1
id=D2
cd "$branch"
sha256sum -c release.sha256
test -s input/approved.json
test ! -f production/$id/complete.json
test "$(df -BG --output=avail .|tail -1|tr -dc 0-9)" -gt 32
export PYTHONPATH="$base/f18858bbb9/vendor:.:src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
"$HOME/envs/sarsmith-v1/bin/python" -Bu experiments/sarsmith_round2/train.py --mode production --model "$base/../models/ChemDFM-v2.0-14B-b3b1d21" --root "$branch/input" --name "$id" --out "$branch/production/$id" &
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
