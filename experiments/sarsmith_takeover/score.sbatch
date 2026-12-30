#!/bin/bash
#SBATCH --partition=RTX6000-4h,A100-4h,L40s-4h,generic-48G
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
set -euo pipefail
export PYTHONPATH=/private/chechik-lab/harelsh2/biu-experiments/run-20261228T095643Z-64d056ec1e/src
echo "83843e16152694514d5afe19288a34e3d81710f1cef64b8726a68a1ef47874ad  m3m/adapter/M3-M/adapter_model.safetensors" | sha256sum -c -
"$HOME/envs/sarsmith-v1/bin/python" -u intervention.py
