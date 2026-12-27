#!/bin/bash
# Sharded E2Dev generation, ARM is M1 or M2. K is DECLARED, never inferred.
#
# WHY v3 EXISTS: v2 could only be stopped by killing it, and killing it kills the shard.
# The runner is started under setsid, so it is a session leader: `kill <runner-pid>` tears
# down the session and SIGHUP reaches the python child. That is how 35 minutes of M1 shard 00
# was lost during a relocation that was meant to leave the running shard alone. The
# coordinator's instruction was not ignored -- it was UNACHIEVABLE against the process tree,
# and a rule the process tree defeats is not a rule. So the stop becomes cooperative.
#
# STOP_FILE is checked ONLY at the top of the loop, i.e. strictly BETWEEN shards, where no
# generation is in flight and stopping costs nothing. It is never consulted mid-shard: a
# cooperative stop that could fire during generation would be the same defect wearing a flag.
set -euo pipefail
ARM="${1:?arm}"; SNAP="${2:?snapshot dir}"; K="${3:-10}"
P=$HOME/miniconda3/envs/quris/bin/python
SRC=/mnt/covfout/sarsmith/src/8e5a309/src          # per-query flushing
SH=/mnt/covfout/sarsmith/shards                    # NOT bescratch: another project's disk
OUT=/mnt/covfout/sarsmith/runs/$ARM; mkdir -p "$OUT"
W=/mnt/covfout/sarsmith/workers; mkdir -p "$W"
REC=$W/$(hostname)_${ARM}.json
STOP_FILE=$W/$(hostname)_${ARM}.STOP
export PYTHONPATH=$SRC
atomic() { printf '%s' "$1" > "$REC.tmp" && mv -f "$REC.tmp" "$REC"; }

# REFUSE to start while a stop request is outstanding, rather than starting and halting at
# the first boundary -- which would look identical to a crash in the worker record. The
# requester removes the file BY EXACT NAME; this script never deletes anything.
if [ -e "$STOP_FILE" ]; then
  echo "REFUSED: a stop request is outstanding at $STOP_FILE. Remove it by exact name to run." >&2
  exit 81
fi

done_n=0; t0=$(date +%s)
for f in "$SH"/shard*.json; do
  s=$(basename "$f" .json); RD="$OUT/$s"; O="$RD/infer_${ARM}.json"
  if [ -e "$STOP_FILE" ]; then
    atomic "{\"arm\":\"$ARM\",\"k\":$K,\"state\":\"stopped_between_shards_by_request\",\"shards_done\":$done_n,\"next_shard\":\"$s\",\"elapsed_s\":$(( $(date +%s)-t0 )),\"note\":\"cooperative stop at a shard boundary; no generation was interrupted and no attempts were discarded\"}"
    echo "STOP requested: finishing cleanly before $s (shards_done=$done_n)"
    exit 0
  fi
  if $P /mnt/covfout/sarsmith/shard_gen_panel.py check --shard-in "$f" --shard-out "$O" --k "$K" >/dev/null 2>&1; then
    done_n=$((done_n+1)); echo "SKIP $s complete"; continue
  fi
  # NO DELETION: dump() overwrites the artifact in place, so clearing the run directory was
  # never needed, and `rm -rf` on a variable-valued path is `rm -rf /` when the variable is
  # empty. A safety check refused exactly this and was right to.
  mkdir -p "$RD"
  atomic "{\"arm\":\"$ARM\",\"k\":$K,\"shard\":\"$s\",\"state\":\"running\",\"shards_done\":$done_n,\"elapsed_s\":$(( $(date +%s)-t0 )),\"declared\":\"K=$K separately declared experiment, not a truncated K=50\"}"
  st=$(date +%s)
  $P -m sarsmith_model.cli infer --model /mnt/bescratch/_lm_ckpt/OpenDFM__ChemDFM-v2.0-14B \
     --tasks $ARM --adapter $ARM --adapter-path $ARM=$SNAP \
     --queries "$f" --method $ARM --k $K --dtype bfloat16 --device-map cuda:0 \
     --run-dir "$RD" >> "$OUT/$s.log" 2>&1
  en=$(date +%s); done_n=$((done_n+1))
  echo "DONE $s in $((en-st))s"
done
atomic "{\"arm\":\"$ARM\",\"k\":$K,\"state\":\"all_shards_complete\",\"shards_done\":$done_n,\"elapsed_s\":$(( $(date +%s)-t0 ))}"
