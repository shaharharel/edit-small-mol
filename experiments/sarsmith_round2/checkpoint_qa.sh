#!/bin/bash
# Wait for the earlier replay to claim its priority slot first.
set -eu
export HF_HUB_OFFLINE=1 PYTHONPATH=$PWD/src
base=$PWD
source_run=$1
shift
deadline=$((SECONDS+7200))
while [[ ! -s "../da7e909a43/mode" && $SECONDS -lt $deadline ]];do sleep 15; done
exec 9>/mnt/covfout/sarsmith/codex_gpu.lock
flock -w 7200 9 || exit 75
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
echo diagnostic >mode
for id in "$@"; do
 mkdir "$id"
 cd "$id"
 echo $$ >pid
 rc=0
 ~/miniconda3/envs/quris/bin/python -u "$base/diagnose.py" "$base/../$source_run" "$id" /mnt/covfout/sarsmith*/ckpt/OpenDFM__ChemDFM-v2.0-14B >diagnostic.jsonl 2>diagnostic.err || rc=$?
 echo "$rc" >diagnostic.exit
 cd "$base"
done
