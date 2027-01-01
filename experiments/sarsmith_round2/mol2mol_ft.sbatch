#!/bin/bash
#SBATCH --account=ug_chechik
#SBATCH --partition=RTX6000-4h,A100-4h,L40s-4h,generic-48G
#SBATCH --gres=gpu:1
#SBATCH --time=03:55:00
#SBATCH --signal=B:USR1@900
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --requeue
set -euo pipefail
cd /private/chechik-lab/harelsh2/wave_1231/mol2mol-ft-v1
case "$1" in 12K|Extended) arm=$1;; *) exit 2;; esac
test -s "verified-$arm.json"
test "$(df -BG --output=avail .|tail -1|tr -dc 0-9)" -gt 32
sha256sum -c --quiet release.sha256
export REINVENT4_ROOT="$PWD" PYTHONPATH="$PWD/vendor:$PWD:$PWD/src" OMP_NUM_THREADS=3
test ! -s "production/$arm/done.json" || exit 0
"$HOME/envs/sarsmith-v1/bin/python" -Bu mol2mol_ft.py frozen "$arm" "production/$arm" production &
pid=$!
trap 'kill -USR1 "$pid" 2>/dev/null || true' USR1 TERM
while true; do
 rc=0
 wait "$pid" || rc=$?
 if ! kill -0 "$pid" 2>/dev/null;then break;fi
done
if [[ $rc == 75 && ${SLURM_RESTART_COUNT:-0} -lt 12 ]];then
 scontrol requeue "$SLURM_JOB_ID"
else
 exit "$rc"
fi
