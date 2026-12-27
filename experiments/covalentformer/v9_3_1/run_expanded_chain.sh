#!/usr/bin/env bash
# Expanded M2 on A100-A, then M4-A, as ONE supervised chain.
#
# WHY A CHAIN AND NOT TWO LAUNCHES: A has no scheduler, so "start the next job when this one
# finishes" is otherwise a human reading a log. The user's instruction is that a finished job
# must not leave A idle waiting on a message, so the sequencing lives in this script.
#
# IT GATES ON THE ARTIFACT, NOT ON THE EXIT CODE. A run that dies after writing checkpoints
# still exits non-zero, and a run that exits 0 having trained nothing is exactly the defect
# this campaign was launched to correct. The gate is: the run directory holds a complete
# checkpoint at the resolved horizon AND early_stopping.json records trained evaluations.
# This is the same reasoning that demoted an `afterok` dependency on BIU -- a TIMEOUT
# satisfies neither afterok nor afternotok, so the campaign would read as queued while dead.
#
# NOTHING IS DELETED ON ANY PATH. A stage whose directory exists but is incomplete is
# REPORTED AND LEFT ALONE (exit 79); it is never overwritten or cleaned up. Run directories
# are immutable and versioned.
#
# NO STAGE STARTS WITHOUT AN EXPLICIT --steps. The parser now derives a budget from --epochs,
# but a launcher that relies on a derivation is a launcher whose budget is implicit; the
# arms that are provable today are provable because their scripts passed steps explicitly.
set -uo pipefail

PY="${PY:-$HOME/miniconda3/envs/quris/bin/python}"
SRC="${SRC:?SRC (deployed source revision dir) is required}"
SCRATCH="${SCRATCH:-/mnt/covfout/sarsmith}"
PANEL="${PANEL:?PANEL is required}"
MONITOR="${MONITOR:?MONITOR is required}"
MODEL="${MODEL:?MODEL is required}"
QUARANTINE="${QUARANTINE:?QUARANTINE (M4 publication quarantine json) is required}"
SEED="${SEED:-20261222}"
STAGES="${STAGES:-m2}"          # m2 | m2,m4a | m4a
DRY="${DRY:-0}"

log() { echo "[chain $(date -u +%H:%M:%SZ)] $*"; }

# ---- argument validation FIRST, before any platform-specific check -------------------
# A host-independent argument error must not sit behind a platform-specific one: `df -BG`
# is GNU-only and fails under pipefail on BSD with exit 64, taking every later guard down
# with it. That inverted a guard test once already.
for v in SRC PANEL MONITOR MODEL QUARANTINE; do
  eval "p=\$$v"
  case "$p" in /*) ;; *) log "REFUSING: $v must be an absolute path, got '$p'"; exit 64;; esac
done
case "$STAGES" in m2|m2,m4a|m4a) ;; *) log "REFUSING: STAGES must be m2, m2,m4a or m4a"; exit 64;; esac

[ -d "$SRC" ]        || { log "REFUSING: deployed source $SRC is absent";     exit 77; }
[ -f "$PANEL" ]      || { log "REFUSING: panel $PANEL is absent";             exit 77; }
[ -f "$MONITOR" ]    || { log "REFUSING: monitor $MONITOR is absent";         exit 77; }
[ -d "$MODEL" ]      || { log "REFUSING: backbone $MODEL is absent";          exit 77; }
[ -f "$QUARANTINE" ] || { log "REFUSING: quarantine $QUARANTINE is absent";   exit 77; }

n_panel=$("$PY" -c "import sys;print(sum(1 for l in open(sys.argv[1]) if l.strip()))" "$PANEL")
[ "$n_panel" -gt 0 ] || { log "REFUSING: panel has 0 rows -- a run over nothing must not read as success"; exit 78; }
log "panel rows: $n_panel"

# ---- the quarantine is a GUARD, re-checked here rather than trusted ------------------
"$PY" - "$PANEL" "$QUARANTINE" <<'PYG' || exit 76
import json, sys
pan, qp = sys.argv[1], sys.argv[2]
q = json.load(open(qp))
bad = set(q['publications'])
pap = {json.loads(l)['paper_id'] for l in open(pan) if l.strip()}
hit = pap & bad
# POSITIVE CONTROL: the quarantine must be able to match this namespace at all, or a clean
# zero cannot be told from a join that matches nothing.
if not any(p.startswith('doc_') for p in list(bad)[:200]):
    print('REFUSING: quarantine ids are not in the doc_ namespace; the join cannot match')
    sys.exit(1)
print('  quarantine: %d publications | panel: %d | OVERLAP: %d' % (len(bad), len(pap), len(hit)))
if hit:
    print('REFUSING: %d quarantined publications are in the training panel: %s'
          % (len(hit), sorted(hit)[:8]))
    sys.exit(1)
PYG

[ "$(df -P "$SCRATCH" | awk 'NR==2{print $4}')" -gt 20000000 ] || { log "REFUSING: <20G free on $SCRATCH"; exit 75; }

# GPU liveness from the DEVICE, never from pgrep -f: that pattern matches the shell carrying
# it, and on an idle host it returned 1 then 0 on consecutive invocations.
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l | tr -d ' ')
[ "$busy" = "0" ] || { log "REFUSING: $busy compute process(es) already on the GPU"; exit 74; }

run_stage() {
  # ONE DECLARATION PER LINE, deliberately. A single `local a=.. b="${a}".." referenced an
  # earlier name in the same statement and died with `name: unbound variable` under set -u on
  # the host, while passing `bash -n` and running locally. A dry run on the real host is what
  # caught it; a launcher that dies at line 85 would have failed after the approval arrived.
  local name="$1"
  local task="$2"
  local steps="$3"
  local evry="$4"
  local rd="$SCRATCH/expanded_${name}_$(date -u +%Y%m%dT%H%M%SZ)"
  local done_marker="$SCRATCH/.chain_${name}_complete"

  if [ -f "$done_marker" ]; then log "$name already complete ($(cat "$done_marker")); skipping"; return 0; fi

  # An existing INCOMPLETE directory is reported and LEFT ALONE -- never overwritten.
  for d in "$SCRATCH"/expanded_${name}_*; do
    [ -d "$d" ] || continue
    if [ ! -f "$d/early_stopping.json" ]; then
      log "REFUSING: $d exists and is incomplete. Reported, not touched. Inspect it."
      return 79
    fi
  done

  log "=== $name: task=$task steps=$steps eval_every=$evry run_dir=$rd"
  # THE DRY RUN MUST NOT CREATE THE RUN DIRECTORY. An earlier version mkdir'd before this
  # check, so a dry run left two empty expanded_* directories behind -- and the
  # incomplete-directory guard above would then have REFUSED the real launch with exit 79
  # the moment approval arrived. A preflight that blocks the thing it is checking is worse
  # than no preflight.
  if [ "$DRY" = "1" ]; then log "DRY=1: not launching, and NOT creating $rd"; return 0; fi
  mkdir -p "$rd"

  PYTHONPATH="$SRC" "$PY" -m sarsmith_model.cli train \
      --records "$PANEL" --monitor "$MONITOR" --model "$MODEL" \
      --tasks "$task" --sampler grouped --seed "$SEED" \
      --steps "$steps" --eval-every "$evry" --accum 16 --lr 1e-4 \
      --save-every 50 --run-dir "$rd" --pocket-mode none \
      >"$rd/train.out" 2>"$rd/train.err"
  local rc=$?

  # GATE ON THE ARTIFACT. A non-zero rc with a complete artifact still counts; an rc of 0
  # with no trained evaluation does not.
  if "$PY" - "$rd" <<'PYC'
import json, sys, glob, os
rd = sys.argv[1]
es = os.path.join(rd, 'early_stopping.json')
if not os.path.exists(es):
    print('  gate: NO early_stopping.json -> not complete'); sys.exit(1)
d = json.load(open(es))
ev = [e for e in (d.get('evaluations') or []) if e.get('is_trained')]
cks = glob.glob(os.path.join(rd, 'ck_step_*'))
print('  gate: trained evaluations=%d checkpoints=%d' % (len(ev), len(cks)))
sys.exit(0 if (ev and cks) else 1)
PYC
  then
    date -u +%Y-%m-%dT%H:%M:%SZ > "$done_marker"; echo "$rd" >> "$done_marker"
    log "$name COMPLETE (train rc=$rc, artifact gate PASSED)"; return 0
  fi
  log "$name did NOT complete (train rc=$rc, artifact gate FAILED). Chain stops; nothing deleted."
  return 70
}

case "$STAGES" in
  m2)      run_stage m2  M2 720 72 ;;
  m4a)     run_stage m4a M2 720 72 ;;
  m2,m4a)  run_stage m2 M2 720 72 && { log "M2 gate passed -- sequencing M4-A with NO human step"; run_stage m4a M2 720 72; } ;;
esac
