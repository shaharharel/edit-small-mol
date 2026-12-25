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

# PID, never a command-line pattern. `pgrep -f run_frozen_sharded` matches ANY command line
# carrying that string -- including the ssh command that invoked this script, and this script
# itself. The baselines owner's liveness field read permanently-green for exactly that reason:
# it was reporting that its own probe was running. A self-matching pattern makes the
# not-running branch unreachable, and the symptom is a green field nobody investigates.
#
# PID_FILE is written by the launcher. If it is absent we REFUSE rather than fall back to a
# pattern: a handoff that cannot identify its target must not guess, because the next line
# after identification used to be a pkill.
PID_FILE="${PID_FILE:-$W/driver.pid}"
[ -f "$PID_FILE" ] || { log "REFUSED: no PID file at $PID_FILE; will not identify the target by pattern"; exit 0; }
P=$(tr -dc '0-9' < "$PID_FILE")
[ -n "$P" ] || { log "REFUSED: PID file holds no number"; exit 0; }
ps -p "$P" >/dev/null 2>&1 || { log "M0-HSY (pid $P) not running; nothing to hand off"; exit 0; }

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
# Signal the PID, never a pattern. `pkill -f run_frozen_sharded` matches every command line
# holding that string: the ssh command that started this, this script, and a sibling probe.
# A pattern kill cannot be narrowed after the fact, and this one sits two lines after a
# liveness check that was itself self-matching -- so the guard and the kill shared a defect.
kill -TERM "$P" 2>/dev/null || log "TERM to pid $P failed (already gone?)"
sleep 10
if ps -p "$P" >/dev/null 2>&1; then
  log "WARNING: still alive after TERM; leaving it rather than forcing"
  exit 1
fi
log "M0-HSY stopped cleanly. queue_runner.sh will take the GPU for the next queued arm."
