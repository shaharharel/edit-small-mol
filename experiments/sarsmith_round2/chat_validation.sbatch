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
w="$base/chat-v3"
case "$1" in
  molopt) weights=little1d__MolOptAgent-7B-9873d26 ;;
  qwen) weights=Qwen__Qwen3-8B-b968826 ;;
  *) exit 2 ;;
esac
[[ "$2" =~ ^[0-9a-f]{64}$ ]]
cd "$base/f18858bbb9"
export PYTHONPATH="$w:$w/src:vendor:.:src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
"$HOME/envs/sarsmith-v1/bin/python" -Bu "$w/chat_validation.py" "$w" "$1" --approved "$2" --weights "$base/../models/$weights" &
pid=$!
trap 'kill -USR1 "$pid" 2>/dev/null || true' USR1
while true;do
 rc=0
 wait "$pid" || rc=$?
 if ! kill -0 "$pid" 2>/dev/null;then break;fi
done
if [[ $rc == 75 && ${SLURM_RESTART_COUNT:-0} -lt 32 ]];then
 scontrol requeue "$SLURM_JOB_ID"
else
 exit "$rc"
fi
