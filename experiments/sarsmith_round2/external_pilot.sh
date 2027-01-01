#!/usr/bin/env bash
# Staged beside immutable dependencies in the A100-A validation release.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
python=$HOME/miniconda3/envs/quris/bin/python
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
cd /mnt/covfout/sarsmith/wave_1231/f18858bbb9
if [[ ${1:-} == preflight ]]; then
  export CUDA_VISIBLE_DEVICES=""
  stage=preflight
  drug=()
else
  exec 9>/mnt/covfout/sarsmith/codex_gpu.lock
  flock 9
  stage=pilot
  drug=(--pilot)
fi
echo "$stage starting $(date -u)"
rc=0
PYTHONPATH=$here:.:src "$python" -Bu "$here/f5_validation.py" "$here" /mnt/covfout/sarsmith*/ckpt/OpenDFM__ChemDFM-v2.0-14B "$stage" || rc=$?
echo "F5 exit $rc $(date -u)"
status=0
PYTHONPATH=$here/native-deps:$here/src "$python" -Bu "$here/drugassist_client.py" "$here" /dev/shm/native-drug "${drug[@]}" || status=$?
echo "DrugAssist exit $status $(date -u)"
exit "$((rc != 0 || status != 0))"
