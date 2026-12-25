#!/usr/bin/env bash
# RESOLVED PRODUCTION LAUNCH -- M1 on B, M2 on A. Every argument is final here.
#
# Nothing in this file is assembled at launch time. The point of writing it now, during
# the approval hold, is that launch is one keystroke and no decision is taken under time
# pressure with a GPU idling. If an argument needs to change, it changes HERE and is
# re-reviewed -- it is not retyped into a terminal at 02:00.
#
#   bash LAUNCH_M1_M2.sh m1      # M1 on A100-B   <- first; unblocks the primary comparison
#   bash LAUNCH_M1_M2.sh m2      # M2 on A100-A   (or on B sequentially if A is busy)
#
# GATED. Production training requires the USER's independent approval, which is not the
# team lead's to give and not mine. This script refuses without the approval file.
set -euo pipefail

WHICH=${1:?m1 or m2}
ZONE=us-central1-b
PROJECT=braided-course-312015

# --- panels: identical on both hosts, hash-verified by the staging owner ---------------
PANELS=/mnt/covfout/sarsmith_e1/panels
TRAIN=$PANELS/fit_only_v3.jsonl          # sha256 7824b830..  3647 rows  408 papers
MONITOR=$PANELS/monitor_only_v3.jsonl    # sha256 d3c17509..   240 rows   24 papers

# --- the backbone is NOT at the same path on the two hosts -----------------------------
# Writing one path and trusting it would fail on whichever host it was not written for.
case "$WHICH" in
  m1) HOST=ai-gpu-a100-b; TASK=M1; CKPT=/mnt/bescratch/_lm_ckpt/ChemDFM-v2.0-14B
      ROOT=/mnt/bescratch ;;
  m2) HOST=ai-gpu-a100-a; TASK=M2; CKPT=/mnt/covfout/sarsmith_e1/ckpt/ChemDFM-v2.0-14B
      ROOT=/mnt/covfout/sarsmith_e1 ;;
  *)  echo "REFUSED: unknown arm '$WHICH' (expected m1 or m2)" >&2; exit 2 ;;
esac

APPROVAL=${APPROVAL:-$ROOT/covf_v93_runs/USER_TRAINING_APPROVAL.json}

# --- the gate --------------------------------------------------------------------------
# Production training is gated on the user's independent review. A gate that can be
# satisfied by the person it is gating is not a gate, so this checks for an approval
# artifact and refuses without one. It does not prompt, and it has no --force.
gcloud compute ssh "$HOST" --zone "$ZONE" --project "$PROJECT" --command \
  "test -f '$APPROVAL'" 2>/dev/null || {
    echo "REFUSED: no user training approval at $HOST:$APPROVAL" >&2
    echo "         Production training is gated on the user's review. Not self-approvable." >&2
    exit 71; }

# --- launch ------------------------------------------------------------------------------
# Detached under nohup so a dropped SSH session does not kill a multi-hour run, and so the
# arm survives this shell exiting. run_one_arm.sh is the SAME unit the dispatcher uses:
# a direct launch and a dispatched launch are one code path, not two.
echo "launching $TASK on $HOST (root $ROOT)"
gcloud compute ssh "$HOST" --zone "$ZONE" --project "$PROJECT" --command \
  "cd $ROOT && ROOT=$ROOT RUNS=$ROOT/covf_v93_runs CODE=$ROOT/sarsmith_code \
   CKPT=$CKPT EPOCHS=3 ACCUM=16 SAVE_EVERY=40 MIN_FREE_GB=20 \
   COVF_PYTHON=\$HOME/miniconda3/envs/quris/bin/python \
   nohup bash $ROOT/sarsmith_code/experiments/covalentformer/v9_3_launch/run_one_arm.sh \
     $WHICH $TASK '$TRAIN' '$MONITOR' \
     > $ROOT/covf_v93_runs/${WHICH}_launch.log 2>&1 &
   sleep 2; echo launched; tail -2 $ROOT/covf_v93_runs/${WHICH}_launch.log"
