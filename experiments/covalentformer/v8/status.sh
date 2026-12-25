#!/bin/bash
# One screen of truth for the v8 training campaign: what each machine is, what it is running, how
# far it has got, and what is queued behind it.
#
# IT IS READ-ONLY. It never starts, stops or relaunches anything -- train_watchdog.sh owns all of
# that. Keeping the reporter and the actor separate means a bug here cannot kill a 10 h run, and
# it means this can be run as often as you like, by hand or from a loop.
#
# WHAT TO LOOK AT FIRST. `status` is the GCE instance state: on PREEMPTIBLE A100s TERMINATED is
# normal and the watchdog restarts it, so the number that matters is not whether a preemption
# happened but whether `trainers` is back to 1 and `step` is climbing again. A machine that is
# RUNNING with trainers=0 for two consecutive reports is the real alarm -- that is the watchdog
# failing to relaunch, usually a lost gcloud credential (grep the watchdog log for "gcloud
# unavailable").
#
# THE EVAL COLUMN IS NOT A PROGRESS BAR. Patience is counted from the BEST reading, so "stale"
# says how many evaluations have passed without improvement and the arm stops when it reaches the
# queue line's patience. A rising eval loss is expected and is not a reason to intervene; these
# arms are selected by generation afterwards, not by loss.
#
# Usage: bash status.sh [--brief]
set -u
BRIEF=0
[ "${1:-}" = "--brief" ] && BRIEF=1
KEY=$HOME/.ssh/google_compute_engine
SSHO="-i $KEY -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=no"
EVERY=450
MACHINES=(
  "A:ai-gpu-a100:us-central1-a:/tmp/ip_A.txt:/tmp/v8_queue_A.txt"
  "B:ai-gpu-a100-b:us-central1-b:/tmp/ip_B.txt:/tmp/v8_queue_B.txt"
)

echo "=== v8 campaign status  $(date '+%Y-%m-%d %H:%M:%S %Z') ==="
# Count only TOP-LEVEL loops. The watchdog spawns subshells of itself for its ssh probes, and a
# `caffeinate` wrapper carries the same command line, so a naive count of matching processes reports
# 2-3 loops whenever a probe happens to be mid-flight -- a false alarm that cost real attention. A
# genuine duplicate is reparented to init, so a watchdog whose parent is another watchdog is a child.
wd=$(ps -eo pid,ppid,command | awk '/train_watchdog.sh/ && !/awk/ && !/caffeinate/ {pid[$1]=1; par[$1]=$2}
  END{for (p in pid) if (!(par[p] in pid)) c++; print c+0}')
echo "watchdog loops running: $wd   (1 is correct; 0 means nothing will recover a preemption)"
if [ -f /tmp/v8_train_watchdog.log ]; then
  echo "watchdog log, last 3 events:"
  tail -3 /tmp/v8_train_watchdog.log | sed 's/^/   /'
  echo "   preemption restarts so far: $(grep -c 'was TERMINATED\|was SUSPENDED\|started at' /tmp/v8_train_watchdog.log 2>/dev/null)"
fi

for spec in "${MACHINES[@]}"; do
  IFS=: read -r N NM ZN IPF QF <<< "$spec"
  IP=$(cat "$IPF" 2>/dev/null || echo "")
  ARM=$(grep -v '^[[:space:]]*$' "$QF" 2>/dev/null | head -1)
  IFS=: read -r RUN DATA RW PAT EV EP IN XTRA <<< "${ARM:-none:::}"
  PAT=${PAT:-5}; EV=${EV:-$EVERY}; EP=${EP:-3}; IN=${IN:--}; XTRA=${XTRA:-}
  QN=$(grep -cv '^[[:space:]]*$' "$QF" 2>/dev/null || echo 0)
  ST=$(gcloud compute instances list --filter="name=$NM" --format="value(status)" 2>/dev/null)
  echo ""
  echo "--- machine $N ($NM, $ZN) : ${ST:-UNKNOWN} at ${IP:-no-ip}"
  if [ -z "$ARM" ]; then
    echo "    queue EMPTY - idle"
    continue
  fi
  echo "    running : $RUN   corpus=$DATA  reason-weight=$RW"
  echo "    schedule: patience $PAT evaluations, eval every $EV steps, epoch budget $EP"
  [ "$IN" != "-" ] && echo "    init    : $IN"
  [ -n "$XTRA" ] && echo "    extra   : $XTRA"
  echo "    queued  : $((QN - 1)) more"
  [ "$BRIEF" = 1 ] && continue
  [ "$ST" != "RUNNING" ] && { echo "    (instance not running - watchdog should restart it)"; continue; }
  ssh -n $SSHO shaharh_quris_ai@"$IP" "
    L=~/covf_v6/sft_runs/$RUN.train.log
    echo -n '    trainers: '
    ps -eo cmd --no-headers | awk '/train_sft.py|train_multiref.py/ && !/awk/ {c++} END{print c+0}'
    echo -n '    step    : '
    tr '\r' '\n' < \$L 2>/dev/null | grep -oE '[0-9]+/[0-9]+ \[[0-9:]+<[0-9:,]+[^]]*\]' | tail -1
    echo
    echo -n '    gpu     : '
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null
    C=\$(ls -d /mnt/covfout/v8_runs/$RUN/checkpoint-* 2>/dev/null | sed 's#.*-##' | sort -n | tail -1)
    if [ -n \"\$C\" ]; then
      python3 -c \"
import json
s=json.load(open('/mnt/covfout/v8_runs/$RUN/checkpoint-\$C/trainer_state.json'))
e=[(h['step'],h['eval_loss']) for h in s['log_history'] if 'eval_loss' in h]
if e:
    b=min(e,key=lambda x:x[1]); stale=(e[-1][0]-b[0])//$EV
    print('    eval    : ' + ' '.join('%d:%.4f'%(st,l) for st,l in e[-6:]))
    print('    best    : %.4f at step %d | stale %d of $PAT evaluations' % (b[1],b[0],stale))
\" 2>/dev/null
      echo \"    ckpts   : \$(ls -d /mnt/covfout/v8_runs/$RUN/checkpoint-* 2>/dev/null | wc -l | tr -d ' ') (latest \$C)\"
    else
      echo '    ckpts   : none yet'
    fi
    echo -n '    disk    : '; df -h /mnt/covfout | tail -1 | awk '{print \$4\" free\"}'
  " 2>/dev/null || echo "    ssh failed (rebooting?)"
done
echo ""
echo "=== queues ==="
for q in /tmp/v8_queue_A.txt /tmp/v8_queue_B.txt; do
  echo "$q:"; grep -v '^[[:space:]]*$' "$q" 2>/dev/null | nl | sed 's/^/   /' || echo "   (empty)"
done
