#!/bin/bash
# Sharded E2Dev generation with restart points. ARM is M1 or M2; K declared, not inferred.
set -euo pipefail
ARM="${1:?arm}"; SNAP="${2:?snapshot dir}"; K="${3:-10}"
P=$HOME/miniconda3/envs/quris/bin/python
SRC=/mnt/covfout/sarsmith/src/ac22396/src
SH=/mnt/bescratch/e2dev_gen/shards
OUT=/mnt/bescratch/e2dev_gen/$ARM; mkdir -p "$OUT"
W=/mnt/covfout/sarsmith/workers; mkdir -p "$W"
REC=$W/$(hostname)_${ARM}.json
export PYTHONPATH=$SRC
atomic() { printf '%s' "$1" > "$REC.tmp" && mv -f "$REC.tmp" "$REC"; }
done_n=0; t0=$(date +%s)
for f in "$SH"/shard*.json; do
  s=$(basename "$f" .json); RD="$OUT/$s"; O="$RD/infer_${ARM}.json"
  if $P /mnt/bescratch/e2dev_panel/shard_gen_panel.py check --shard-in "$f" --shard-out "$O" --k "$K" >/dev/null 2>&1; then
    done_n=$((done_n+1)); echo "SKIP $s complete"; continue
  fi
  rm -rf "$RD"; mkdir -p "$RD"
  atomic "{\"arm\":\"$ARM\",\"k\":$K,\"shard\":\"$s\",\"state\":\"running\",\"shards_done\":$done_n,\"elapsed_s\":$(( $(date +%s)-t0 )),\"declared\":\"K=$K separately declared experiment, not a truncated K=50\"}"
  st=$(date +%s)
  $P -m sarsmith_model.cli infer --model /mnt/bescratch/_lm_ckpt/OpenDFM__ChemDFM-v2.0-14B \
     --tasks $ARM --adapter $ARM --adapter-path $ARM=$SNAP \
     --queries "$f" --method $ARM --k $K --dtype bfloat16 --device-map cuda:0 \
     --run-dir "$RD" >> "$OUT/$s.log" 2>&1
  en=$(date +%s)
  done_n=$((done_n+1))
  echo "DONE $s in $((en-st))s"
done
atomic "{\"arm\":\"$ARM\",\"k\":$K,\"state\":\"all_shards_complete\",\"shards_done\":$done_n,\"elapsed_s\":$(( $(date +%s)-t0 ))}"
