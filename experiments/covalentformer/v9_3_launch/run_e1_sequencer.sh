#!/usr/bin/env bash
# =============================================================================
# E1 SEQUENCER -- dependency-ordered execution for the 12h and 24h schedules.
#
# WHAT THIS IS FOR: an approved experiment starts when its resources free,
# instead of waiting for someone to notice that the previous one finished.
#
# IT CANNOT START E1 TRAINING WITHOUT THE INDEPENDENT PREFLIGHT APPROVAL.
# That is enforced below as a REFUSAL, not a convention -- see require_approval.
# After today, anything that depends on someone remembering is not implemented.
# =============================================================================
set -euo pipefail

ROOT=${ROOT:-/mnt/bescratch}
RUNS=$ROOT/covf_v93_runs
CODE=$ROOT/sarsmith_code
PY=${COVF_PYTHON:-$HOME/miniconda3/envs/quris/bin/python}
CKPT=$ROOT/_lm_checkpoints_baselines/ChemDFM-v2.0-14B
PANEL=$ROOT/covf_v93_panels/matched_core_train_v3.jsonl
DEV=$ROOT/covf_v93_panels/matched_core_dev_v1.jsonl
QUERIES=${QUERIES:-$ROOT/covf_v93_panels/DEV_QUERY_INPUTS.json}
APPROVAL=$RUNS/E1_PREFLIGHT_APPROVAL.json
HORIZON=${HORIZON:-24}            # 12 or 24
SEQ_LOG=$RUNS/sequencer.log

# The log directory must exist before the first log line, and logging must never be
# what kills the script. Found by testing the refusal paths: with $RUNS absent, tee
# failed, pipefail fired, and the gate exited 1 from the LOG instead of 70 from its
# own refusal. It still refused -- the safe direction -- but a reader doing forensics
# on the exit code would have been told the wrong story about why.
mkdir -p "$RUNS" 2>/dev/null || true
log() {
  printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*" | tee -a "$SEQ_LOG" || \
    printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"
}

# -----------------------------------------------------------------------------
# THE GATE. E1 training does not begin without an approval artifact that this
# script did not and cannot write.
#
# Checked properties, each of which has to hold:
#   - the file exists                     (absent != approved)
#   - approved === true                   (a missing flag is unknown, not a pass)
#   - approver is not this automation     (self-approval is not approval)
#   - it names the evidence sha256 it approved, and that sha256 still matches
#     the evidence file on disk NOW
#
# The last one is the point. An approval that does not name what it approved
# would let the evidence change after sign-off and keep the sign-off -- the
# stale-pin failure, applied to a human decision instead of a number.
# -----------------------------------------------------------------------------
require_approval() {
  local ev="$RUNS/PREFLIGHT_TRAINING_EVIDENCE.json"
  if [ ! -f "$APPROVAL" ]; then
    log "REFUSED: no preflight approval at $APPROVAL."
    log "         E1 training does not start without it. This is not a warning."
    exit 70
  fi
  if [ ! -f "$ev" ]; then
    log "REFUSED: approval exists but the evidence it refers to ($ev) does not."
    exit 71
  fi
  "$PY" - "$APPROVAL" "$ev" <<'PYEOF' || exit 72
import hashlib, json, sys
appr_path, ev_path = sys.argv[1], sys.argv[2]
a = json.load(open(appr_path))
if a.get('approved') is not True:
    sys.exit("REFUSED: approved is %r, not true. A missing or false flag is "
             "unknown, and a pass is never inferred from a file existing."
             % a.get('approved'))
who = (a.get('approver') or '').strip()
if not who or who.lower() in ('sequencer', 'automation', 'train-owner', 'self'):
    sys.exit("REFUSED: approver is %r. The preflight gate is INDEPENDENT; a run "
             "approving itself is the gate not existing." % who)
named = a.get('evidence_sha256')
if not named:
    sys.exit("REFUSED: the approval does not name the evidence sha256 it "
             "approved, so it cannot be shown to apply to the evidence on disk.")
actual = hashlib.sha256(open(ev_path,'rb').read()).hexdigest()
if named != actual:
    sys.exit("REFUSED: approval names evidence %s but the file on disk is %s. "
             "The evidence changed after sign-off; re-approve against the "
             "current artifact." % (named[:16], actual[:16]))
print("[gate] approval OK: %s approved evidence %s" % (who, actual[:16]))
PYEOF
}

preflight_disk() {
  local free; free=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc '0-9')
  log "disk: ${free}G free on $ROOT"
  [ "$free" -ge 25 ] || { log "REFUSED: under 25G free"; exit 73; }
}

gpu_idle() { [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; }

# One heavy job at a time on B. Jobs that the ORDER calls parallel are
# dependency-parallel; this box has ONE A100, so they are run back to back.
# Saying "parallel" and serialising silently would misreport the schedule.
await_gpu() {
  local i
  for i in $(seq 1 240); do gpu_idle && return 0; sleep 30; done
  log "REFUSED: GPU still busy after 2h"; exit 74
}

run_arm() {   # run_arm <name> <task> <extra args...>
  local name=$1 task=$2; shift 2
  local d=$RUNS/e1_$name
  if [ -f "$d/train_${task}.json" ]; then log "SKIP $name (already complete)"; return 0; fi
  await_gpu
  log "=== $name (task $task) ==="
  mkdir -p "$d"
  ( cd "$CODE" && PYTHONPATH=$CODE/src "$PY" -u -m sarsmith_model.cli train \
      --model "$CKPT" --records "$PANEL" --dev-records "$DEV" \
      --tasks "$task" --run-dir "$d" --sampler grouped \
      --accum 16 --epochs 3 --early-stop --exclude-disconnected \
      --dtype bfloat16 --device-map cuda:0 "$@" ) 2>&1 \
    | grep -vE 'it/s\]|it\]' | tee -a "$d/console.log"
  [ -f "$d/train_${task}.json" ] || { log "FAILED: $name produced no artifact"; exit 75; }
  log "ok $name"
}

main() {
  mkdir -p "$RUNS"; : > "$SEQ_LOG"
  log "E1 sequencer, ${HORIZON}h horizon, panel $(basename "$PANEL")"
  preflight_disk

  # STAGE A -- frozen controls. No adapter, no training, so NO approval needed:
  # these are measurements of the untrained backbone and gate nothing.
  log "--- stage A: frozen controls (M0-Y, M0-HSY) ---"
  await_gpu
  ( cd "$CODE" && bash experiments/covalentformer/v9_3_launch/run_00_arm_m0.sh ) || {
      log "stage A failed"; exit 76; }

  # STAGE B..E are E1 TRAINING. The gate stands here, before the first one.
  require_approval

  log "--- stage B: M1, M2 (dependency-parallel; serialised on one GPU) ---"
  run_arm m1 M1
  run_arm m2 M2

  log "--- stage C: best-checkpoint evaluation for M1, M2 ---"
  for a in m1 m2; do
    await_gpu
    ( cd "$CODE" && PYTHONPATH=$CODE/src "$PY" -u -m sarsmith_model.cli infer \
        --model "$CKPT" --queries "$QUERIES" --run-dir "$RUNS/e1_${a}_eval" \
        --tasks "$(echo "$a" | tr 'a-z' 'A-Z')" --k 50 \
        --adapter-path "$(echo "$a" | tr 'a-z' 'A-Z')=$RUNS/e1_$a/best" \
        --dtype bfloat16 --device-map cuda:0 ) 2>&1 | grep -vE 'it/s\]|it\]'
  done

  log "--- stage D: M3-R, M3-M (dependency-parallel; serialised) ---"
  run_arm m3r M3-R
  run_arm m3m M3-M

  log "--- stage E: autonomous M3 chain evaluation ---"
  await_gpu
  ( cd "$CODE" && PYTHONPATH=$CODE/src "$PY" -u -m sarsmith_model.cli infer \
      --model "$CKPT" --queries "$QUERIES" --run-dir "$RUNS/e1_m3_eval" \
      --tasks M3 --budget-k 50 \
      --adapter-path "M3-R=$RUNS/e1_m3r/best" "M3-M=$RUNS/e1_m3m/best" \
      --dtype bfloat16 --device-map cuda:0 ) 2>&1 | grep -vE 'it/s\]|it\]'

  if [ "$HORIZON" -ge 24 ]; then
    # Stage F: reasoning-intervention diagnostics.
    #
    # THE SCRIPT DOES NOT EXIST YET. It is named here because the order names the
    # stage, and the sequencer has to say where it would go -- but an absent stage
    # must announce itself as UNIMPLEMENTED, not run and fail.
    #
    # The first version of this block was `bash run_04_interventions.sh || log "stage F
    # failed"`, which would have reported a file that was never written as diagnostics
    # that ran and did not work. Those are different facts and only one of them is
    # actionable. An absence with no note is indistinguishable from an omission, and an
    # absence reported as a failure is worse: it sends the reader to debug a thing that
    # is not there.
    local f=experiments/covalentformer/v9_3_launch/run_04_interventions.sh
    log "--- stage F (24h only): reasoning-intervention diagnostics ---"
    if [ ! -f "$CODE/$f" ]; then
      log "stage F NOT IMPLEMENTED: $f does not exist. Stages A..E are unaffected"
      log "                        and their results stand. This is not a failure of"
      log "                        the diagnostics; the diagnostics were never written."
      printf '%s\n' '{"stage":"F","state":"NOT_IMPLEMENTED","script":"'"$f"'",' \
             '"note":"named by the order, not yet written; A..E unaffected"}' \
        > "$RUNS/stage_F_state.json"
    else
      await_gpu
      ( cd "$CODE" && bash "$f" ) \
        || log "stage F RAN AND FAILED -- diagnostics only, does not invalidate A..E"
    fi
  fi

  log "--- collecting REPORTING.md evidence ---"
  ( cd "$CODE" && PYTHONPATH=$CODE/src "$PY" -m sarsmith_model.cli report \
      --runs "$RUNS" --out "$RUNS/REPORTING.md" ) || log "report step failed"
  log "=== SEQUENCER COMPLETE ==="
}

main "$@"
