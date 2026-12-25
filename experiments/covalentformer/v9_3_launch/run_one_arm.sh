#!/usr/bin/env bash
# ONE ARM, ON ONE HOST. The unit the dispatcher hands to a worker, and the unit a human
# runs directly when the dispatcher is not in play -- deliberately the same script, so a
# direct launch and a dispatched launch are not two different code paths that can drift.
#
# Usage: run_one_arm.sh <name> <task> <train_panel> <monitor_panel> [extra cli args...]
set -euo pipefail

NAME=${1:?arm name, e.g. m1}
TASK=${2:?task, one of M1 M2 M3-R M3-M}
TRAIN=${3:?fit-only training panel}
MONITOR=${4:?monitor-only panel}
shift 4 || true

ROOT=${ROOT:-/mnt/bescratch}
RUNS=${RUNS:-$ROOT/covf_v93_runs}
CODE=${CODE:-$ROOT/sarsmith_code}
PY=${COVF_PYTHON:-$HOME/miniconda3/envs/quris/bin/python}
CKPT=${CKPT:?CKPT must be set: the backbone differs per host and has no safe default}
EPOCHS=${EPOCHS:-3}
ACCUM=${ACCUM:-16}
D=$RUNS/$NAME

log() { echo "[$(date -u +%H:%M:%S)] $*"; }
die() { log "REFUSED: $*"; exit 76; }

# --- preflight: refuse rather than discover these mid-run ------------------------------
[ -f "$TRAIN" ]   || die "training panel not found: $TRAIN"
[ -f "$MONITOR" ] || die "monitor panel not found: $MONITOR"
[ -d "$CKPT" ]    || die "backbone not found on this host: $CKPT"

# The PRE-SPLIT panel contains the monitor papers. Fitting on it leaks the monitor set
# into training and makes early stopping select on papers the model has already seen.
case "$(basename "$TRAIN")" in
  matched_core_train_*) die "TRAIN is $(basename "$TRAIN"), a PRE-SPLIT panel";;
esac

# Disk, before writing anything. A run that dies at 90% with no space has cost more than
# the check: checkpoints are written under $RUNS and the backbone alone is 28G.
# MIN_FREE_GB is a PARAMETER, not a constant, so the tiny-backend rehearsal can run on a
# small scratch volume without the check being deleted. The production default is
# unchanged at 20G; a rehearsal lowers it explicitly and visibly rather than the check
# being commented out for testing and silently left that way.
MIN_FREE_GB=${MIN_FREE_GB:-20}
avail=$(df -Pk "$RUNS" 2>/dev/null | awk 'NR==2{print int($4/1048576)}')
if [ -n "$avail" ] && [ "$avail" -lt "$MIN_FREE_GB" ]; then
  die "only ${avail}G free under $RUNS, need >=${MIN_FREE_GB}G"
fi

mkdir -p "$D"

# --- the arm ---------------------------------------------------------------------------
# --monitor is REQUIRED, not optional. Without it early stopping has nothing to evaluate
# on and silently does not run, and the evidence then says max_epochs_reached -- which is
# exactly what a run that genuinely never improved reports. The two are indistinguishable
# after the fact, so the flag is passed unconditionally and never defaulted away.
log "arm $NAME task $TASK on $(hostname) -> $D"
log "  train=$(basename "$TRAIN") monitor=$(basename "$MONITOR") epochs=$EPOCHS accum=$ACCUM"

cd "$CODE"
PYTHONPATH=$CODE/src "$PY" -u -m sarsmith_model.cli train \
    --model "$CKPT" \
    --records "$TRAIN" --monitor "$MONITOR" --run-dir "$D" \
    --tasks "$TASK" --arms M1 M2 M3-R M3-M \
    --sampler grouped --pocket-mode none --exclude-disconnected \
    --rank 32 --alpha 64 --dropout 0.05 --lr 1e-4 \
    --accum "$ACCUM" --epochs "$EPOCHS" --steps 0 \
    --dtype bfloat16 --device-map cuda:0 \
    --save-every "${SAVE_EVERY:-40}" "$@" 2>&1 \
  | grep -vE 'it/s\]|it\]' | tee -a "$D/console.log"

# PIPESTATUS, not $?. The pipe into grep/tee means $? is tee's status, which is 0 even
# when training aborted -- a failed arm would be reported as a success and its dependent
# decode would run on a half-trained adapter.
rc=${PIPESTATUS[0]}
[ "$rc" -eq 0 ] || die "arm $NAME exited $rc"
[ -f "$D/train_${TASK}.json" ] || die "arm $NAME produced no evidence artifact"
log "ok $NAME"
