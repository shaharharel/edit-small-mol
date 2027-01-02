#!/bin/bash
#SBATCH --account=ug_chechik
#SBATCH --job-name=val-DA-client
#SBATCH --partition=A100-4h,L40s-4h,RTX6000-4h,generic-48G
#SBATCH --time=03:59:00
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --output=drugassist-%A_%a.log
# Submit only through the campaign owner after 35-record qualification, from the
# staged release directory. For arrays pass zero-based task ID and fixed width.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${DRUG_SHARDS:?provide immutable shard count from controller}"
idx=${SLURM_ARRAY_TASK_ID:-0}
(( idx < DRUG_SHARDS && DRUG_SHARDS <= 308 ))
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/native-deps:$PWD/src:$HOME/envs/sar-tokenizer-1229"
root=/private/chechik-lab/harelsh2
test -f pilot/pilot.json
sha256sum --quiet -c release.sha256
case "${DRUG_ARM:?specify the qualified arm}" in
    v2) options=() ;;
    v3) options=(--calibration) ;;
    v4) options=(--calibration --strong-suffix) ;;
    *) exit 2 ;;
esac
exec "$HOME/envs/sarsmith-v1/bin/python" -Bu experiments/sarsmith_round2/drugassist_validation.py run "${options[@]}" \
    --dataset "$root/wave_1231/input/dataset/validation.parquet" \
    --weights "$root/models/DrugAssist" --pilot "$PWD/pilot" \
    --output "$PWD/DrugAssist-client-$DRUG_ARM" --shard "$idx" --shards "$DRUG_SHARDS"
