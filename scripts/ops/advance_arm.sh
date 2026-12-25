#!/bin/bash
# advance_arm.sh -- launch ONE queued arm on THIS host when the GPU is genuinely free.
# Runs from cron. Survives any Claude session dying. Cannot duplicate a running job.
#
# Refuses unless ALL hold:
#   1. A lock is acquired (mkdir, atomic) -- no second copy of this script proceeds.
#   2. No python process is running on this host.
#   3. GPU memory in use is below the threshold.
#   4. The arm has no run directory with a train_log.jsonl -- never restarts completed work.
#   5. The approval artifact exists.
set -u
ARM="${1:?arm}"; TASK="${2:?task}"; ROOT="${3:?root}"; CODE="${4:?code}"; CKPT="${5:?ckpt}"
RUNS="$ROOT/covf_v93_runs"; LOCK="$RUNS/.advance_${ARM}.lock"
PANELS=/mnt/covfout/sarsmith_e1/panels
TRAIN=$PANELS/fit_only_v3.jsonl; MONITOR=$PANELS/monitor_only_v3.jsonl
log() { echo "[$(date -u +%H:%M:%S)] $*" >> "$RUNS/advance_${ARM}.log"; }

mkdir "$LOCK" 2>/dev/null || { log "lock held, another copy is deciding"; exit 0; }
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

# 4: never restart work that already started -- checked BEFORE anything else mutates
if [ -s "$RUNS/$ARM/train_log.jsonl" ]; then
  log "REFUSED: $ARM already has train_log.jsonl ($(wc -l < "$RUNS/$ARM/train_log.jsonl") steps). Not restarting."
  exit 0
fi
# 2: any python at all means something is using this box
# `pgrep -c` PRINTS 0 and EXITS 1 when nothing matches, so `|| echo 0` appends a SECOND
# zero and the integer test below dies with "integer expression expected" -- which took the
# ACCEPT path with it. The refusal branch worked, so a test that only saw a busy host
# reported this script healthy. Capture stdout only and default the empty case.
n=$(pgrep -c -x python 2>/dev/null); n=${n:-0}
case "$n" in (*[!0-9]*|"") log "REFUSED: python count unreadable: '$n'"; exit 0 ;; esac
[ "$n" -eq 0 ] || { log "waiting: $n python process(es) still running"; exit 0; }
# 3: GPU must actually be free, not just process-free
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
[ -n "$used" ] || { log "REFUSED: cannot read GPU memory"; exit 0; }
[ "$used" -lt 2000 ] || { log "waiting: GPU still holds ${used} MiB"; exit 0; }
# 5: the gate
APPROVAL="$ROOT/USER_TRAINING_APPROVAL.json"
[ -f "$APPROVAL" ] || { log "REFUSED: no approval artifact at $APPROVAL"; exit 0; }
# all conditions met
mkdir -p "$RUNS"
log "LAUNCHING $TASK: gpu ${used} MiB free, 0 python procs, no prior train_log"
cd "$ROOT" || exit 1
ROOT="$ROOT" RUNS="$RUNS" CODE="$CODE" CKPT="$CKPT" EPOCHS=3 ACCUM=16 SAVE_EVERY=40 MIN_FREE_GB=20 \
  COVF_PYTHON="$HOME/miniconda3/envs/quris/bin/python" \
  nohup bash "$CODE/experiments/covalentformer/v9_3_launch/run_one_arm.sh" \
    "$ARM" "$TASK" "$TRAIN" "$MONITOR" >> "$RUNS/${ARM}_launch.log" 2>&1 &
log "launched pid $!"
