#!/bin/bash
# Incremental, resumable, NON-DESTRUCTIVE sync of v93 cofold outputs.
# No --delete anywhere. Historical predictions are never touched.
DEST=/Users/shaharharel/Documents/github/edit-small-mol/data/v93_cofold_out
LOG=$DEST/sync.log
SSH="ssh -i $HOME/.ssh/google_compute_engine -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=30"
U=shaharh_quris_ai
# A SPOT preempt gives the instance a NEW external IP. A hard-coded IP keeps the loop alive while
# it copies nothing (17 h were lost that way on 2026-12-24), so resolve by instance name each pass.
ip_of () {
  gcloud compute instances describe "$1" --zone "$2" --project braided-course-312015 \
    --format='get(networkInterfaces[0].accessConfigs[0].natIP)' 2>/dev/null | tr -d '[:space:]'
}
sync_one () {
  local tag=$1 ip=$2
  mkdir -p "$DEST/$tag"
  # structures + confidence + markers. The per-residue dumps WERE excluded as volatile;
  # order 03 requires confidence preserved at the pause, and they measure 61 MB against a
  # 2,517 MB tree -- the exclusion was never buying anything worth the gap it left.
  rsync -rltz \
    -e "$SSH" "$U@$ip:v93_cofold_out/" "$DEST/$tag/predictions/" >> "$LOG" 2>&1
  # inputs + logs + driver (small)
  rsync -rltz -e "$SSH" \
    "$U@$ip:v93_cofold/cofold/" "$DEST/$tag/inputs/" >> "$LOG" 2>&1
  rsync -rltz -e "$SSH" "$U@$ip:v93_msa/" "$DEST/$tag/msa_cache/" >> "$LOG" 2>&1
  # v93_driver2.sh was in this list and does not exist: the driver is v93_driver5.sh. So
  # "back up the driver config" has been copying nothing, silently, for the life of this
  # script -- the same stale-driver-name defect the tick prompt carries a warning about.
  for f in MANIFEST_v5.tsv yaml_smi_map.tsv v93_progress.log v93_startup.log \
           v93_conf_summary.json v93_driver5.sh v93_sup_once.sh v93_supervisor.sh \
           resume_after_boot.sh v93_boltz.log v93_driver5.out; do
    rsync -ltz -e "$SSH" "$U@$ip:$f" "$DEST/$tag/" >> "$LOG" 2>&1
  done
  echo "$(date -u +%FT%TZ) $tag cif=$(find "$DEST/$tag/predictions" -name '*_model_0.cif' 2>/dev/null|wc -l|tr -d ' ') conf=$(find "$DEST/$tag/predictions" -name 'confidence_*.json' 2>/dev/null|wc -l|tr -d ' ')" >> "$LOG"
}
echo "=== $(date -u +%FT%TZ) sync pass start ===" >> "$LOG"
A_IP=$(ip_of ai-gpu-a100   us-central1-a)
B_IP=$(ip_of ai-gpu-a100-b us-central1-b)
[ -n "$A_IP" ] && sync_one A "$A_IP" || echo "$(date -u +%FT%TZ) A: could not resolve IP, SKIPPED" >> "$LOG"
[ -n "$B_IP" ] && sync_one B "$B_IP" || echo "$(date -u +%FT%TZ) B: could not resolve IP, SKIPPED" >> "$LOG"
echo "=== $(date -u +%FT%TZ) sync pass end: total cif=$(find "$DEST" -name '*_model_0.cif'|wc -l|tr -d ' ') ===" >> "$LOG"
