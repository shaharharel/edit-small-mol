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
# NO DEFAULT. The v1 default used to live here, and an unspecified panel silently
# selected the WRONG POPULATION -- the pre-split panel, monitor papers included --
# while every log line and every artifact read exactly as it does on the right one.
#
# The default is REMOVED rather than repointed at v3. A default that happens to be
# correct today is still a value nobody chose, and "a default is not a declaration"
# is the same rule that made --budget-k fail at parse time. An unspecified panel is
# now a refusal.
: "${TRAIN:?TRAIN is required and has no default. Pass the FIT-ONLY panel explicitly,
   e.g. TRAIN=\$PANELS/fit_only_v3.jsonl. The pre-split panels (matched_core_train_*)
   contain monitor papers and must NOT be used for fitting.}"
: "${MONITOR:?MONITOR is required and has no default. Pass the monitor-only panel,
   e.g. MONITOR=\$PANELS/monitor_only_v3.jsonl. Early stopping evaluates on it, so a
   run with no monitor panel cannot stop on evidence.}"
DEV=${DEV:-$MONITOR}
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
require_file "$TRAIN" "fit-only training panel"
require_file "$MONITOR" "monitor-only panel"

# A panel named matched_core_train_* is the PRE-SPLIT population. Refuse it by name:
# passing it explicitly is still the wrong population, and the explicitness of the
# mistake does not make it a choice anyone would defend.
case "$(basename "$TRAIN")" in
  matched_core_train_*) die "TRAIN is $(basename "$TRAIN"), a PRE-SPLIT panel that \
contains monitor papers. Fitting on it leaks the monitor set into training and makes \
every early-stopping decision circular. Pass fit_only_v3.jsonl." ;;
esac

# THE OVERLAP ASSERTION, against what the run will actually CONSUME.
# Checking the manifest would prove a property of a file; this proves a property of
# this run. The launcher asks the CLI for its own dry-run selection -- the same
# eligibility, exclusion and sampler path the training step takes -- and refuses if any
# consumed example belongs to a monitor paper. A preflight that exercises a different
# code path than the run is not a preflight.
log "verifying fit/monitor disjointness against the DRY-RUN SELECTION, not the manifest"
# --run-dir is REQUIRED by select-dryrun and was missing: the gate died at argparse
# before measuring anything. The launcher would have failed at its first real step.
$PY -u -m sarsmith_model.cli select-dryrun \
    --records "$TRAIN" --monitor "$MONITOR" --run-dir "$R/selection" \
    --tasks M1 M2 M3-R M3-M --max-episodes "$EPISODES" \
    --sampler grouped --exclude-disconnected \
    --out "$R/LAUNCHER_SELECTION_PROOF.json" || die \
  "dry-run selection refused: see $R/LAUNCHER_SELECTION_PROOF.json"
require_verdict "$R/LAUNCHER_SELECTION_PROOF.json" PASS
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
  # --monitor IS REQUIRED HERE. Without it early stopping has nothing to evaluate on
  # and silently does not run: the arm trains its full schedule and the evidence says
  # max_epochs_reached, which is indistinguishable from a run that genuinely never
  # improved. The monitor panel was passed to SELECTION and omitted from TRAINING --
  # so the launcher proved the fit/monitor split it then did not use.
  $PY -u -m sarsmith_model.cli train --records "$TRAIN" --monitor "$MONITOR" \
      --run-dir "$d" \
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
