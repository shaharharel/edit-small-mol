#!/usr/bin/env bash
# v9.3 item 5, stage 3: the matched comparison at 512 episodes, accum 16, up to 3 epochs,
# with intermediate checkpoints evaluated on development data.
#
# BLOCKED until the connectivity policy is frozen: 3 of 16 dev queries have exclusively
# disconnected reference products, and the same policy applies to this training
# population. Set CONNECTIVITY_POLICY_FROZEN=1 only once the data owner has supplied the
# filtered panel (or the rule), and point TRAIN/DEV at it. Excluded salt-containing
# records are counted separately and never desalted.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source experiments/covalentformer/v9_3_launch/lib_gate.sh

export PYTHONPATH=src
R=${R:-/mnt/bescratch/covf_v93_runs}
PANELS=${PANELS:-/mnt/bescratch/covf_v93_panels}
TRAIN=${TRAIN:-$PANELS/matched_core_train_v1.jsonl}
DEV=${DEV:-$PANELS/matched_core_dev_v1.jsonl}
EPISODES=${EPISODES:-512}
ACCUM=${ACCUM:-16}
EPOCHS=${EPOCHS:-3}

[ "${CONNECTIVITY_POLICY_FROZEN:-0}" = "1" ] || die \
  "connectivity policy is not frozen. 3 of 16 dev queries have exclusively disconnected \
reference products and the same rule applies to this training population. Freezing the \
population before the rule is set would make this comparison unrepeatable. Set \
CONNECTIVITY_POLICY_FROZEN=1 and point TRAIN/DEV at the filtered panel."

require_disk 40
require_gpu_free
require_file "$TRAIN" "matched training panel"
require_file "$DEV" "matched dev panel"
require_verdict "$R/g2_resume/resume_comparison.json" PASS
for task in M1 M3-M M2 M3-R; do
  require_verdict "$R/g1_overfit_$task/overfit_gate.json" PASS
done
log "stages 1 verified; connectivity policy declared frozen by the caller"

# DORMANT TRAP, recorded rather than left for the next person to re-find.
# This stage specifies work in EPOCHS (--epochs 3), which is safe ONLY because every arm
# here runs --sampler grouped. Measured on the post-exclusion 512-episode panel:
#
#     grouped       906 units/epoch  -> accum 16 x 3 epochs = 169 steps
#     row_uniform  3911 rows/epoch   -> accum 16 x 3 epochs = 733 steps
#
# So adding a row-uniform comparator HERE while keeping "3 epochs" would recreate exactly
# the defect item 3 was raised to fix -- 169 steps against 733, a 4.3x mismatch wearing a
# sampler's name -- at the real budget rather than the smoke budget. Anyone adding such an
# arm must switch this stage to matched --steps, as stage 2 does, and must NOT simply
# reuse --epochs.
#
# Disabled for this comparison, asserted by omission AND by flag:
#   pocket conditioning (--pocket-mode none), explicit edit supervision,
#   contrastive training, partial tasks. None are enabled anywhere below.
for task in M1 M2 M3-R M3-M; do
  d=$R/s3_${task}
  log "=== matched arm $task: $EPISODES episodes, accum $ACCUM, up to $EPOCHS epochs ==="
  $PY -u -m covalentformer_model.cli train --records "$TRAIN" --run-dir "$d" \
      --tasks "$task" --arms M1 M2 M3-R M3-M --max-episodes "$EPISODES" \
      --sampler grouped --pocket-mode none --exclude-disconnected \
      --rank 32 --alpha 64 --dropout 0.05 --lr 1e-4 \
      --accum "$ACCUM" --epochs "$EPOCHS" --steps 0 \
      --save-every "${SAVE_EVERY:-40}" 2>&1 | grep -vE 'it/s\]|it\]'
  persist_resolved "$d"
  require_file "$d/train_$task.json" "training evidence"
done

log "=== STAGE 3 TRAINING COMPLETE -- scoring is the inference owner's path ==="
log "Next: decode each arm at 50 product attempts (M3 as 5 plans x 10 products) through"
log "inference.decode_direct / decode_chain, reporting R and M quality SEPARATELY."
