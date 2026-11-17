#!/usr/bin/env bash
# Release the A100 as soon as nothing needs it, and release it even if things went wrong.
#
# The failure this guards against is an overnight A100 left billing because a training run
# crashed at 02:00 and nothing was watching for anything except success. So the exit condition
# is "no GPU work is running", not "the work succeeded":
#
#   - the W3 chain writes W3_CHAIN.DONE whether training succeeded or not; or
#   - no boltz / python training process is alive on the box for CONFIRM consecutive checks
#     (one check is not enough: processes briefly disappear between chain stages).
#
# It also stops on a hard deadline, because a hung job holds a GPU exactly as expensively as
# a working one.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ZONE=us-central1-a
BOX=ai-gpu-a100
LOG=data/tier4_scored/sec7_145_progress.log
INTERVAL=300
CONFIRM=3            # consecutive idle checks before believing it
DEADLINE=$(( $(date +%s) + 20*3600 ))
say() { echo "$(date -u +'%F %H:%M:%S') | [stopwatch] $*" | tee -a "$LOG"; }

say "armed (interval ${INTERVAL}s, idle confirm ${CONFIRM}, deadline 20h)"
idle=0
while :; do
  sleep "$INTERVAL"

  st=$(gcloud compute instances describe "$BOX" --zone "$ZONE" \
        --format='value(status)' 2>/dev/null || echo UNREACHABLE)
  if [ "$st" = "TERMINATED" ]; then say "already TERMINATED, nothing to do"; exit 0; fi

  if [ "$(date +%s)" -ge "$DEADLINE" ]; then
    say "20h DEADLINE reached -- stopping regardless"
    gcloud compute instances stop "$BOX" --zone "$ZONE" >/dev/null 2>&1 \
      && say "STOPPED (deadline)" || say "stop FAILED -- CHECK MANUALLY"
    exit 0
  fi

  # one ssh round trip answers both questions
  out=$(gcloud compute ssh "$BOX" --zone "$ZONE" --command \
        'test -f /home/shaharh_quris_ai/w3/W3_CHAIN.DONE && echo MARKER
         pgrep -f "boltz predict" >/dev/null 2>&1 && echo BOLTZ
         pgrep -f "train_sft.py|sample_programmes.py" >/dev/null 2>&1 && echo TRAIN' \
        2>/dev/null || echo SSHFAIL)

  # sshd on this box flaps under load; a failed probe is not evidence of idleness
  if echo "$out" | grep -q SSHFAIL; then
    say "ssh probe failed (sshd flaps under load) -- not counting as idle"
    continue
  fi

  busy=no
  echo "$out" | grep -qE 'BOLTZ|TRAIN' && busy=yes

  if [ "$busy" = yes ]; then
    [ "$idle" -gt 0 ] && say "work resumed, idle counter reset"
    idle=0
    continue
  fi

  idle=$((idle+1))
  if echo "$out" | grep -q MARKER; then
    say "W3 chain marker present and no GPU work running -- stopping"
  else
    say "no GPU work running ($idle/$CONFIRM consecutive)"
  fi
  if [ "$idle" -ge "$CONFIRM" ]; then
    gcloud compute instances stop "$BOX" --zone "$ZONE" >/dev/null 2>&1 \
      && say "$BOX STOPPED" || say "stop FAILED -- CHECK MANUALLY"
    exit 0
  fi
done
