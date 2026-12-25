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
# THE FIT-ONLY PANEL, not matched_core_train_*. This read matched_core_train_v3, which
# is the PRE-SPLIT population: it contains the monitor papers. Fitting on it leaks the
# monitor set into training, so early stopping would have been selecting checkpoints on
# papers the model had already been trained on -- and run_03 refuses that panel BY NAME
# while this sequencer loaded it silently. The dev panel was additionally still v1.
PANEL=${TRAIN:-$ROOT/covf_v93_panels/fit_only_v3.jsonl}
MONITOR=${MONITOR:-$ROOT/covf_v93_panels/monitor_only_v3.jsonl}
QUERIES=${QUERIES:-$ROOT/covf_v93_panels/DEV_QUERY_INPUTS.json}
case "$(basename "$PANEL")" in
  matched_core_train_*) echo "REFUSED: PANEL is $(basename "$PANEL"), a PRE-SPLIT panel \
containing monitor papers; use fit_only_v3.jsonl" >&2; exit 79;;
esac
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

# ---- WORKERS -------------------------------------------------------------------------
# TWO A100s, and they are INTERCHANGEABLE. An earlier version of this file said "this box
# has ONE A100" and ran dependency-parallel arms back to back. That was wrong: it came
# from a stale hardware constraint, and planning around it cost real wall time.
#
# Arms are therefore dispatched to whichever worker is FREE, never to a named host, and
# an idle GPU is never reserved for a future dependency. Two workers may not claim the
# same GPU -- that is a refusal, not a convention, because two trainers on one card
# silently halve each other's throughput and neither run's timing means anything.
WORKERS=${WORKERS:-"ai-gpu-a100-a ai-gpu-a100-b"}
ZONE=${ZONE:-us-central1-b}
PROJECT=${PROJECT:-braided-course-312015}
CLAIMS=$RUNS/_claims
mkdir -p "$CLAIMS" 2>/dev/null || true

# SINGLE COORDINATOR. Exactly one dispatcher may run at a time, enforced by its own
# exclusive lock, so mkdir atomicity only has to hold against this process rather than
# against a second dispatcher on another machine sharing a filesystem whose locking
# semantics we have not verified. A claims directory that is NOT genuinely shared would
# let two coordinators each believe they hold every GPU -- and NFS is exactly where that
# assumption quietly fails. Rather than verify that, we remove the need for it.
COORD_LOCK=$RUNS/_coordinator.lock
if ! mkdir "$COORD_LOCK" 2>/dev/null; then
  holder=$(cat "$COORD_LOCK/host" 2>/dev/null || echo unknown)
  pid=$(cat "$COORD_LOCK/pid" 2>/dev/null || echo ?)
  echo "REFUSED: another coordinator holds $COORD_LOCK (host $holder pid $pid). \
Exactly one dispatcher may run. If that coordinator is dead, remove the lock by hand \
AFTER confirming no training process is alive on either GPU." >&2
  exit 80
fi
hostname > "$COORD_LOCK/host" 2>/dev/null || true
echo $$ > "$COORD_LOCK/pid" 2>/dev/null || true
# Released on ANY exit, including failure -- but claims are reconciled first, so the
# lock never outlives the thing it protects.
trap '_reconcile_claims 2>/dev/null; rm -rf "$COORD_LOCK" 2>/dev/null' EXIT

worker_free() {   # worker_free <host>  -- idle GPU AND no live claim
  local h=$1
  [ -e "$CLAIMS/$h.claim" ] && return 1
  local used
  used=$(gcloud compute ssh "$h" --zone "$ZONE" --project "$PROJECT" \
           --command 'nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits' \
           2>/dev/null | tr -dc '0-9')
  [ -n "$used" ] && [ "$used" -lt 2000 ]
}

# CLAIM_TRIES/CLAIM_SLEEP are injectable so the exhaustion path can be TESTED. A retry
# budget that can only be exercised by waiting two hours is a branch nobody ever runs.
CLAIM_TRIES=${CLAIM_TRIES:-240}
CLAIM_SLEEP=${CLAIM_SLEEP:-30}

claim_worker() {  # claim_worker <arm> -> echoes the host it claimed
  local arm=$1 i h
  for i in $(seq 1 "$CLAIM_TRIES"); do
    for h in $WORKERS; do
      if worker_free "$h"; then
        # mkdir is the atomic primitive here: two sequencers racing for one host
        # cannot both succeed, so "no two workers on one GPU" holds without a lock file
        # that a crash would leave behind as a permanent claim.
        if mkdir "$CLAIMS/$h.claim" 2>/dev/null; then
          echo "$arm" > "$CLAIMS/$h.claim/arm"
          printf '%s' "$h"; return 0
        fi
      fi
    done
    sleep "$CLAIM_SLEEP"
  done
  # To STDERR. claim_worker's stdout IS its return value -- `h=$(claim_worker ...)` --
  # so a log line written to stdout here would be captured as a hostname. Caught by the
  # dispatch test, which saw "C=[[20:26] REFUSED: no free worker...]" where it expected
  # an empty string: the refusal text was being handed back as the worker to run on.
  log "REFUSED: no free worker for $arm after $CLAIM_TRIES tries" >&2
  return 74
}

release_worker() { rm -rf "$CLAIMS/$1.claim" 2>/dev/null || true; }

gpu_idle() { [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; }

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
      --model "$CKPT" --records "$PANEL" --monitor "$MONITOR" \
      --tasks "$task" --run-dir "$d" --sampler grouped \
      --accum 16 --epochs 3 --steps 0 --exclude-disconnected \
      --dtype bfloat16 --device-map cuda:0 "$@" ) 2>&1 \
    | grep -vE 'it/s\]|it\]' | tee -a "$d/console.log"
  [ -f "$d/train_${task}.json" ] || { log "FAILED: $name produced no artifact"; exit 75; }
  log "ok $name"
}

# An interrupted dispatcher (Ctrl-C, SIGTERM, preemption) must not leave claims behind.
# A stranded claim is indistinguishable from a busy GPU and blocks every later run.
_reconcile_claims() {
  local c
  for c in "$CLAIMS"/*.claim; do
    [ -e "$c" ] || continue
    log "reconciling stranded claim $(basename "$c") held by $(cat "$c/arm" 2>/dev/null)" >&2
    rm -rf "$c" 2>/dev/null || true
  done
}
trap '_reconcile_claims' INT TERM

dispatch_pair() {   # dispatch_pair <name1> <task1> <name2> <task2>
  local n1=$1 t1=$2 n2=$3 t2=$4 h1 h2 pid1 pid2 rc1 rc2
  h1=$(claim_worker "$n1") || exit 74
  log "  $n1 ($t1) -> $h1"
  remote_arm "$h1" "$n1" "$t1" & pid1=$!
  if ! h2=$(claim_worker "$n2"); then
    # The first claim is already held. Exiting here without releasing it strands a
    # worker that is doing nothing, and the next dispatcher sees the GPU as busy
    # forever. Kill the arm we started before giving its card back.
    log "no second worker for $n2; reconciling $n1 before exit" >&2
    kill "$pid1" 2>/dev/null || true
    wait "$pid1" 2>/dev/null || true
    release_worker "$h1"
    exit 74
  fi
  log "  $n2 ($t2) -> $h2"
  remote_arm "$h2" "$n2" "$t2" & pid2=$!
  [ "$h1" != "$h2" ] || { log "REFUSED: both arms claimed $h1"; exit 77; }
  # `wait $pid; rc=$?` under set -e EXITS on the first failing worker, so the second
  # wait never runs: the sibling is never reconciled and NEITHER claim is released. The
  # dispatcher would leave two stranded claims and a possibly-still-running remote job.
  # `|| rc=$?` is what makes the failure a value instead of an exit.
  rc1=0; rc2=0
  wait "$pid1" || rc1=$?
  wait "$pid2" || rc2=$?
  # Released only AFTER both waits return. Releasing a claim whose remote job is still
  # running would let the next arm be dispatched onto an occupied GPU -- two trainers on
  # one card, which is the exact thing the claim exists to prevent.
  release_worker "$h1"; release_worker "$h2"
  [ $rc1 -eq 0 ] && [ $rc2 -eq 0 ] || {
    # A failed arm must NOT unlock its dependent generation. Stage C reads these
    # directories; letting it run on a half-trained arm would score a run that never
    # finished and report it as a result.
    log "REFUSED: $n1 exit $rc1, $n2 exit $rc2 -- dependent stages do not run"; exit 78; }
}

remote_arm() {      # remote_arm <host> <name> <task>
  local h=$1 name=$2 task=$3
  gcloud compute ssh "$h" --zone "$ZONE" --project "$PROJECT" --command \
    "bash $ROOT/run_one_arm.sh '$name' '$task' '$TRAIN' '$MONITOR'" \
    >> "$RUNS/e1_${name}.remote.log" 2>&1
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

  log "--- stage B: M1 and M2 CONCURRENTLY, one per free worker ---"
  dispatch_pair m1 M1 m2 M2

  log "--- stage C: best-checkpoint evaluation for M1, M2 ---"
  for a in m1 m2; do
    await_gpu
    ( cd "$CODE" && PYTHONPATH=$CODE/src "$PY" -u -m sarsmith_model.cli infer \
        --model "$CKPT" --queries "$QUERIES" --run-dir "$RUNS/e1_${a}_eval" \
        --tasks "$(echo "$a" | tr 'a-z' 'A-Z')" --k 50 \
        --adapter-path "$(echo "$a" | tr 'a-z' 'A-Z')=$RUNS/e1_$a/best" \
        --dtype bfloat16 --device-map cuda:0 ) 2>&1 | grep -vE 'it/s\]|it\]'
  done

  log "--- stage D: M3-R and M3-M CONCURRENTLY, one per free worker ---"
  dispatch_pair m3r M3-R m3m M3-M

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
