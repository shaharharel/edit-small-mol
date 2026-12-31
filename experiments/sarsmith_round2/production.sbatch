#!/bin/bash
#SBATCH --job-name=sar-ext1
#SBATCH --account=ug_chechik
#SBATCH --partition=RTX6000-4h,A100-4h,L40s-4h,generic-48G
#SBATCH --gres=gpu:1
#SBATCH --time=03:55:00
#SBATCH --signal=B:USR1@900
#SBATCH --requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --array=0-7%8
#SBATCH --output=logs/%x-%A-%a.log
set -euo pipefail
: "${SAR_ROOT:?}" "${SAR_MODEL:?}" "${SAR_OUT:?}" "${SAR_PYTHON:?}" "${SLURM_ARRAY_TASK_ID:?}"
test -s "$SAR_ROOT/approved.json" || exit 77
ids=(A1 A2 A3 A6 B1 B2 B3 B4)
id=${ids[$SLURM_ARRAY_TASK_ID]}
export HF_HUB_OFFLINE=1 PYTHONPATH=vendor:.:src OMP_NUM_THREADS=4
nvidia-smi --query-gpu=name,memory.total --format=csv
"$SAR_PYTHON" experiments/sarsmith_round2/train.py --root "$SAR_ROOT" --name "$id" --out "$SAR_OUT/$id" --model "$SAR_MODEL" --mode production &
pid=$!
trap 'kill -USR1 "$pid" 2>/dev/null || true' USR1 TERM
while true;do
 rc=0
 wait "$pid" || rc=$?
 if ! kill -0 "$pid" 2>/dev/null;then break;fi
done
if [[ $rc == 75 && ${SLURM_RESTART_COUNT:-0} -lt 12 ]]; then
  scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
  exit 0
fi
exit "$rc"
