#!/bin/bash
set -eu
export HF_HUB_OFFLINE=1 PYTHONPATH=$PWD/src
exec 9>/mnt/covfout/sarsmith/codex_gpu.lock
flock -w 7200 9 || exit 75
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
base=$PWD
mode=$1
shift
[[ $mode = dev || $mode = replay ]] || exit 64
echo "$mode" >mode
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
