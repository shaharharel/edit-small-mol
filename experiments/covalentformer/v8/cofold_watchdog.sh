#!/bin/bash
# Self-healing watchdog for the external cofold run on A and B.
#
# WHY A SEPARATE LONG-LIVED PROCESS. The Monitor tool caps at 30 minutes, so recovery that lives
# inside a monitor has an unwatched window every time one expires before the next is armed. A was
# preempted during exactly such a gap and sat down until the next status check noticed. This loop
# runs for hours, so recovery no longer depends on re-arming cadence. The monitor stays useful for
# visibility -- but it must be READ-ONLY, or the two race and produce duplicate runners.
#
# SELF-MATCHING TRAPS, both already paid for on this run:
#   * pkill -f "boltz predict" matches the SHELL RUNNING THIS COMMAND, because the command text
#     contains that string. Use [b]oltz.
#   * ps | grep "run_cofold_queue.py" matches it the same way. Use awk with !/awk/.
#
# EXPLICIT KEY. After a laptop reboot the ssh-agent is empty, so agent-based ssh fails with
# 'Permission denied' and the loop logs 'ssh failed (rebooting?)' forever without relaunching.
# Both ssh calls therefore name the GCE key directly.
#
# Writes one line per event to the log; check with: tail -f /tmp/cofold_watchdog.log
set -u
LOG=/tmp/cofold_watchdog.log
IPF_A=/tmp/ip_A.txt
IPF_B=/tmp/ip_B.txt
say() { echo "$(date '+%H:%M:%S') $*" >> "$LOG"; }

relaunch() {  # $1 = ip
  ssh -n -i $HOME/.ssh/google_compute_engine -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=30 -o StrictHostKeyChecking=no shaharh_quris_ai@"$1" \
    'mountpoint -q /mnt/covfout || { sudo mkdir -p /mnt/covfout; sudo mount -o discard,defaults /dev/disk/by-id/google-covfout /mnt/covfout; sudo chown -R $USER:$USER /mnt/covfout; }
     pkill -f "[b]oltz predict" 2>/dev/null; sleep 2
     tmux kill-session -t cofold 2>/dev/null
     tmux new-session -d -s cofold "bash /mnt/covfout/launch_ext.sh >>/mnt/covfout/cofold_ext.stdout 2>&1"
     sleep 14
     printf "runners=%s cifs=%s" \
       "$(ps -eo cmd --no-headers | awk "/cofold_queue/ && !/awk/ {c++} END{print c+0}")" \
       "$(find /mnt/covfout/out -name "*.cif" 2>/dev/null|wc -l|tr -d " ")"' 2>/dev/null
}

say "watchdog started (pid $$)"
while true; do
  for spec in "A:ai-gpu-a100:us-central1-a:$IPF_A" "B:ai-gpu-a100-b:us-central1-b:$IPF_B"; do
    N=${spec%%:*}; rest=${spec#*:}
    NM=${rest%%:*}; rest=${rest#*:}
    ZN=${rest%%:*}; IPF=${rest#*:}
    IP=$(cat "$IPF" 2>/dev/null || echo "")

    ST=$(gcloud compute instances list --filter="name=$NM" --format="value(status)" 2>/dev/null)
    if [ -z "$ST" ]; then
      say "$N: gcloud unavailable (auth?) - cannot check or recover"
      continue
    fi
    if [ "$ST" != "RUNNING" ]; then
      r=$(gcloud compute instances start "$NM" --zone="$ZN" 2>&1)
      if echo "$r" | grep -q "external IP is"; then
        nip=$(echo "$r" | grep -oE "external IP is [0-9.]+" | awk '{print $4}')
        say "$N: was $ST, started at $nip"
        echo "$nip" > "$IPF"
        ssh-keygen -R "$nip" >/dev/null 2>&1
        sleep 45
        say "$N: relaunch -> $(relaunch "$nip")"
      else
        say "$N: $ST, start refused ($(echo "$r" | grep -oE 'reason: [a-zA-Z]+' | head -1))"
      fi
      continue
    fi

    # running: keep the cached IP honest, then make sure a runner exists
    aip=$(gcloud compute instances describe "$NM" --zone="$ZN" \
           --format="value(networkInterfaces[0].accessConfigs[0].natIP)" 2>/dev/null)
    if [ -n "$aip" ] && [ "$aip" != "$IP" ]; then
      say "$N: ip $IP -> $aip"
      echo "$aip" > "$IPF"; ssh-keygen -R "$aip" >/dev/null 2>&1; IP=$aip
    fi
    [ -z "$IP" ] && continue

    st=$(ssh -n -i $HOME/.ssh/google_compute_engine -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=no \
          shaharh_quris_ai@"$IP" 'L=/mnt/covfout/cofold_ext.log
            printf "%s %s %s" \
              "$(ps -eo cmd --no-headers | awk "/cofold_queue/ && !/awk/ {c++} END{print c+0}")" \
              "$(grep -c "QUEUE COMPLETE" "$L" 2>/dev/null)" \
              "$(( $(date +%s) - $(stat -c %Y "$L" 2>/dev/null || date +%s) ))"' 2>/dev/null)
    [ -z "$st" ] && { say "$N: ssh failed at $IP (rebooting?)"; continue; }
    run=$(echo "$st" | cut -d' ' -f1); cmp=$(echo "$st" | cut -d' ' -f2); age=$(echo "$st" | cut -d' ' -f3)
    if [ "${cmp:-0}" -gt 0 ] 2>/dev/null; then
      say "$N: QUEUE COMPLETE - leaving it alone"
    elif [ "${run:-0}" -eq 0 ] 2>/dev/null; then
      say "$N: no runner, relaunching -> $(relaunch "$IP")"
    elif [ "${run:-0}" -gt 1 ] 2>/dev/null; then
      say "$N: WARNING $run runners racing"
    fi
  done
  sleep 180
done
