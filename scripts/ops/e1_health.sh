#!/usr/bin/env bash
# E1 overnight health probe. Runs ON a GPU host from cron, every 5 minutes.
#
# Writes one JSON line per run to $LEDGER. Designed around the failure the team hit
# repeatedly today: a probe that cannot reach its subject printing a confident value
# instead of refusing. Every field here is either a measurement or the string
# "UNMEASURED" with a reason -- never a default that reads like a reading.
#
# GPU utilisation alone is NOT evidence of progress: a hung process pins a card at
# 100%. Progress is the step counter moving between two probes, so this records the
# counter and leaves the comparison to the reader, who has the previous line.
set -u
LEDGER="${E1_LEDGER:-/mnt/covfout/sarsmith_e1/ledger/health.jsonl}"
RUNS="${E1_RUNS:-/mnt/covfout/sarsmith_e1/runs}"
mkdir -p "$(dirname "$LEDGER")" 2>/dev/null

j() { printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'; }
now=$(date -u +%Y-%m-%dT%H:%M:%SZ)
host=$(hostname)

if command -v nvidia-smi >/dev/null 2>&1; then
  q=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
  if [ -n "$q" ]; then
    gutil=$(echo "$q" | awk -F', *' '{print $1}'); gmem=$(echo "$q" | awk -F', *' '{print $2}')
    gtot=$(echo "$q" | awk -F', *' '{print $3}')
  else gutil='"UNMEASURED"'; gmem='"UNMEASURED"'; gtot='"UNMEASURED"'; fi
else gutil='"UNMEASURED"'; gmem='"UNMEASURED"'; gtot='"UNMEASURED"'; fi

# Count by comm, never by a pattern this script's own command line contains.
nproc=$(ps -eo comm= 2>/dev/null | grep -cx python || echo 0)
disk=$(df -P /mnt/covfout 2>/dev/null | awk 'NR==2{print $4}'); [ -z "$disk" ] && disk='"UNMEASURED"'

# Newest run dir, its last log line, and how stale it is.
latest=$(ls -1dt "$RUNS"/*/ 2>/dev/null | head -1)
if [ -n "$latest" ]; then
  run=$(basename "$latest")
  # `xargs ls -1t` with EMPTY input still runs `ls`, which lists the CURRENT DIRECTORY
  # and hands back whatever stale file happens to sit there. That is how this probe spent
  # three deploys reporting 103 faults and a 4-hour-old log against a healthy run: the
  # find matched nothing, and the absence was rendered as a confident reading of someone
  # else's file. -r makes xargs do nothing when given nothing.
  log=$(find "$latest" -type f \( -name "*.log" -o -name "*.out" -o -name "*.err" \) \
        -newermt "-1 hour" 2>/dev/null | xargs -r ls -1t 2>/dev/null | head -1)
  # Progress of a GENERATION run is its output growing, not a log line. Count the
  # output files and the bytes they hold; both are monotonic and neither needs the
  # run to log anything in a format this script has to guess at.
  out_files=$(find "$latest" -type f -name "*.json*" 2>/dev/null | wc -l | tr -d " ")
  out_bytes=$(find "$latest" -type f -name "*.json*" -exec stat -c %s {} + 2>/dev/null \
              | awk "{t+=\$1} END{print t+0}")
  # Freshest write anywhere in the run tree: the honest liveness signal.
  fresh=$(find "$latest" -type f -newermt "-1 hour" 2>/dev/null | wc -l | tr -d " ")
  if [ -n "$log" ]; then
    age=$(( $(date +%s) - $(stat -c %Y "$log" 2>/dev/null || echo 0) ))
    step=$(grep -oE '"step": *[0-9]+' "$log" 2>/dev/null | tail -1 | grep -oE '[0-9]+')
    [ -z "$step" ] && step='"UNMEASURED"'
    # Fault scan: these must never be silently tolerated overnight.
    # Word boundaries matter: a bare `inf` matches "inference" and a bare `nan` matches
    # "nanomolar". The first version of this line reported 103 faults against a healthy
    # run -- a monitor that cries wolf all night is worse than no monitor, because the
    # real fault arrives looking exactly like the noise.
    case "$log" in
      *.log|*.out|*.err)
        fault=$(grep -ciE '\bnan\b|[-+]?\binf\b|CUDA out of memory|RuntimeError|Traceback' \
                "$log" 2>/dev/null || echo 0) ;;
      *) fault='"NOT_A_LOG"' ;;   # not scanned, and said so rather than reported as 0
    esac
  else age='"NO_RECENT_LOG"'; step='"UNMEASURED"'; fault='"NO_RECENT_LOG"'; fi
  ckpt=$(ls -1d "$latest"/ck_step_* 2>/dev/null | wc -l | tr -d ' ')
else run=NONE; age='"UNMEASURED"'; step='"UNMEASURED"'; fault='"UNMEASURED"'; ckpt=0;
     out_files=0; out_bytes=0; fresh=0; fi

printf '{"ts":"%s","host":"%s","gpu_util":%s,"gpu_mem_mib":%s,"gpu_total_mib":%s,"python_procs":%s,"disk_free_kb":%s,"run":"%s","log_age_s":%s,"last_step":%s,"fault_hits":%s,"checkpoints":%s,"out_files":%s,"out_bytes":%s,"files_written_last_hour":%s}\n' \
  "$now" "$(j "$host")" "$gutil" "$gmem" "$gtot" "$nproc" "$disk" "$(j "${run:-NONE}")" "$age" "$step" "$fault" "$ckpt" "${out_files:-0}" "${out_bytes:-0}" "${fresh:-0}" >> "$LEDGER"
