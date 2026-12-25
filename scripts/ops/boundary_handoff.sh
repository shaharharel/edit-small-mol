#!/bin/bash
# boundary_handoff.sh -- hand host A from M0-HSY to M2 at a SAFE SHARD BOUNDARY.
# P1 training outranks P3 baselines, but a shard killed mid-flight loses its work.
# So: wait for the in-flight shard to write its infer_*.json, THEN stop, THEN let
# the advance watchdog take the GPU. Completed shards stay on disk and M0-HSY
# resumes later by skipping shards that already hold output.
set -u
W=/mnt/covfout/sarsmith_e1/runs/m0hsy_shards
LOG=/mnt/covfout/sarsmith_e1/runs/boundary_handoff.log
LOCK=/tmp/.boundary_handoff.lock
log(){ echo "[$(date -u +%H:%M:%S)] $*" >> "$LOG"; }
mkdir "$LOCK" 2>/dev/null || exit 0
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

P=$(pgrep -f run_frozen_sharded | head -1)
[ -n "$P" ] || { log "M0-HSY not running; nothing to hand off"; exit 0; }

# Which shard is in flight: has a config but no output
INFLIGHT=""
for d in "$W"/shard_*; do
  [ -d "$d" ] || continue
  if [ -f "$d/resolved_config.json" ] && ! ls "$d"/infer_*.json >/dev/null 2>&1; then
    INFLIGHT="$d"; break
  fi
done
[ -n "$INFLIGHT" ] || { log "no in-flight shard found; refusing to act"; exit 0; }

if ls "$INFLIGHT"/infer_*.json >/dev/null 2>&1; then
  log "boundary reached at $(basename "$INFLIGHT")"
else
  log "waiting: $(basename "$INFLIGHT") has no output yet"
  exit 0
fi

done_n=$(ls -d "$W"/shard_*/infer_*.json 2>/dev/null | wc -l)
log "stopping M0-HSY at shard boundary: $done_n shard(s) complete and durable"
pkill -f run_frozen_sharded
sleep 10
if pgrep -f run_frozen_sharded >/dev/null; then
  log "WARNING: still alive after TERM; leaving it rather than forcing"
  exit 1
fi
log "M0-HSY stopped cleanly. advance_arm.sh will take the GPU for M2."
