#!/bin/bash
#SBATCH --account=ug_chechik
#SBATCH --partition=RTX6000-4h,A100-4h,L40s-4h,generic-48G
#SBATCH --gres=gpu:1
#SBATCH --time=01:55:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
set -euo pipefail
base=/private/chechik-lab/harelsh2/wave_1231
stage=$base/strict-v1/diagnostic/$1
[[ $1 =~ ^B[1-4]$ ]]
cd "$base/f18858bbb9"
export PYTHONPATH=vendor:.:src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
py="$HOME/envs/sarsmith-v1/bin/python"
dir=$base/strict-v1/diagnostic
test ! -f "$stage/report.json"
ln -s "$base/strict-v1/production/$1/best.pt" "$stage/best.pt"
ln -s "$base/strict-v1/production/$1/complete.json" "$stage/complete.json"
"$py" -Bu "$dir/jepa_selected.py" prepare "$base/input" "$stage"
"$py" -Bu "$dir/jepa_selected.py" "$stage" "$1" "$base/../models/ChemDFM-v2.0-14B-b3b1d21"
