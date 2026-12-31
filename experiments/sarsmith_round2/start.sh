#!/bin/bash
set -eu
export HF_HUB_OFFLINE=1 PYTHONPATH=$PWD/src
if [[ $1 = reciprocal ]]; then
 deadline=$((SECONDS+7200))
 while [[ ! -s ../da7e909a43/mode && $SECONDS -lt $deadline ]];do sleep 15; done
fi
exec 9>/mnt/covfout/sarsmith/codex_gpu.lock
flock -w 7200 9 || exit 75
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
base=$PWD
mode=$1
shift
[[ $mode = wavecheck || $mode = margin_check || $mode = tags || $mode = concise || $mode = heldout || $mode = dev || $mode = replay || $mode = reciprocal || $mode = cycle30 ]] || exit 64
echo "$mode" >mode
if [[ $mode = tags || $mode = concise ]];then mode=heldout;fi
if [[ $mode = wavecheck || $mode = reciprocal || $mode = cycle30 ]];then mode=replay;fi
for id in "$@";do
 mkdir "$id"
 cd "$id"
 ln -s ../fixture.json ../negative.json ../critic.pt .
 scratch=$(mktemp -d /dev/shm/sar2."$id".XXXXXXXX)
 echo "$scratch" > scratch
 echo $$ > pid
 rc=0
 ~/miniconda3/envs/quris/bin/python -u "$base/$mode.py" "$id" /mnt/covfout/sarsmith*/ckpt/OpenDFM__ChemDFM-v2.0-14B "$scratch" >run.jsonl 2>stderr || rc=$?
 echo "$rc" >exit
 if [[ "$rc" != 0 ]] && grep -q ZeroDivisionError stderr;then exit "$rc";fi
 cd "$base"
done
