#!/bin/bash
#SBATCH --partition=RTX6000-4h,A100-4h,L40s-4h,generic-48G
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
set -euo pipefail
umask 077
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 SAR_MODEL=/private/chechik-lab/harelsh2/models/ChemDFM-v2.0-14B-b3b1d21
unset SAR_SHARD
[[ $(df -Pk .|awk 'END{print $4}') -gt 20971520 ]]
nvidia-smi --query-gpu=name --format=csv,noheader|grep -Ei 'A100|L40S|RTX (PRO )?6000'
"$HOME/envs/sarsmith-v1/bin/python" -c 'import torch,transformers;print(torch.__version__,transformers.__version__)' > versions
"$HOME/envs/sarsmith-v1/bin/python" -Bu simple.py M0-HSY
echo ok > parity.done
