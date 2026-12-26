#!/bin/bash
# Liveness for a running arm. SEPARATE FILE from the runner's record, deliberately:
#   <host>_<ARM>.json       the runner's DECLARATION  (arm, k, allocation, declared) -- written
#                           once per shard, correct, and by design not a heartbeat
#   <host>_<ARM>_live.json  this file: ADVANCING counters that go STALE when work stops
# Two writers on one path race; two files cannot. And the distinction is real -- a declaration
# that never changes is not a defect, while a liveness field that never changes is.
#
# The defect this fixes: state:"running" with elapsed_s 0 at every read cannot distinguish a
# working run from one that hung thirty seconds after writing it. A permanently-green liveness
# field is the exact shape this project has a standing rule about, and I shipped one.
#
# It never edits the runner's script: bash reads a script incrementally, so overwriting one
# mid-execution is its own incident.
set -uo pipefail
ARM="$1"; OUTDIR="$2"
REC=/mnt/covfout/sarsmith/workers/$(hostname)_${ARM}_live.json
t0=$(date +%s)
while true; do
  # Count COMPLETED shards from artifacts on disk, not from a variable we increment: a counter
  # in a dead process keeps its last value, while a file count is read fresh every time.
  nshards=$(ls -d "$OUTDIR"/shard*/ 2>/dev/null | wc -l | tr -d ' ')
  ndone=$(ls "$OUTDIR"/shard*/infer_${ARM}.json 2>/dev/null | wc -l | tr -d ' ')
  cur=$(ls -dt "$OUTDIR"/shard*/ 2>/dev/null | head -1 | xargs -r basename 2>/dev/null)
  log="$OUTDIR/${cur}.log"
  lbytes=$(stat -c %s "$log" 2>/dev/null || echo 0)
  lage=$(( $(date +%s) - $(stat -c %Y "$log" 2>/dev/null || date +%s) ))
  gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
  alive=$(pgrep -f 'sarsmith_model[.]cli' >/dev/null 2>&1 && echo true || echo false)
  printf '{"arm":"%s","updated_at":"%s","updated_epoch":%s,"elapsed_s":%s,"shards_started":%s,"shards_with_artifact":%s,"current_shard":"%s","current_log_bytes":%s,"current_log_age_s":%s,"gpu_mem_mib":%s,"gpu_util_pct":%s,"cli_process_alive":%s,"note":"advancing counters; STALE updated_epoch means not healthy. shards_with_artifact counts files on disk, not an in-process counter. current_log_age_s IS NOT A STALL SIGNAL for the direct arms: cli prints nothing between adapter load and the end of a shard, so it climbs to the whole shard duration on a perfectly healthy run. The M3 chain does print per plan/product, so it is informative there. gpu_util_pct is the field that separates holding VRAM while hung from working."}' \
    "$ARM" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(date +%s)" "$(( $(date +%s) - t0 ))" \
    "${nshards:-0}" "${ndone:-0}" "${cur:-none}" "${lbytes:-0}" "${lage:-0}" "${gpu:-0}" "${util:-0}" "$alive" \
    > "$REC.tmp" && mv -f "$REC.tmp" "$REC"
  sleep 60
done
