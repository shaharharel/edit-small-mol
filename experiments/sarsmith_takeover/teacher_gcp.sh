#!/bin/bash
set -euo pipefail
root=/mnt/covfout/sarsmith
cd "$root"
exec 9>codex_gpu.lock
flock -n 9
[[ $(hostname -s) == ai-gpu-a100 ]]
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
export PYTHONPATH="$root/src/codex1243/src"
mkdir codex_teacher_1243
cd codex_teacher_1243
ln -s "$root/expanded_m3m_20261227T182048Z/snapshot_best_step_000060" m3m
"$HOME/miniconda3/envs/quris/bin/python" -B -u "$root/src/codex1243/experiments/sarsmith_takeover/intervention.py" --gcp
echo DONE
