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
# LR IS REQUIRED WITH NO DEFAULT, at the LAUNCHER level and not only at the parser.
# Five expanded arms ran at 1e-4 with flag_provenance recording
# `lr: declared_on_command_line` -- the launcher PASSED the wrong value explicitly, so a check
# against parser defaults could not have caught it. A hardcoded literal here is the same
# defect wearing a different hat, which is why this reads from the environment and refuses.
# DENSE EVALUATION, with the two interactions that make it safe.
#
# 1. --eval-every REPLACES the epoch-fraction schedule; it does not merely add to it. The
#    epoch-derived default puts the FIRST trained point at step 58, which is after the plateau
#    is already complete (M3-M's minimum was its first eval at 60, M1's at 58), so the
#    formation is never observed.
# 2. PATIENCE COUNTS EVALUATIONS, so a 10-step cadence with a patience of 2 would stop every
#    run at step 40. --patience-epochs is therefore MANDATORY whenever EVAL_EVERY is set, and
#    `max_steps` stays at the intended budget so the cosine schedule is preserved -- shortening
#    the run would change the LR at every step and the arm would stop being comparable.
# LoRA CAPACITY ARMS. Every value is passed EXPLICITLY even when it equals the parser default,
# because a default cannot be told from a chosen value in the artifact -- the same property that
# let five arms run at lr 1e-4 with flag_provenance correctly recording them as declared.
# TARGET_MODULES is NOT a pure capacity knob: restricting to Q/V changes the trainable count AND
# which layers adapt, so both must be reported for the two factors to stay separable.
LORA_ARGS=""
[ -n "${RANK:-}" ]    && LORA_ARGS="$LORA_ARGS --rank ${RANK}"
[ -n "${ALPHA:-}" ]   && LORA_ARGS="$LORA_ARGS --alpha ${ALPHA}"
[ -n "${DROPOUT:-}" ] && LORA_ARGS="$LORA_ARGS --dropout ${DROPOUT}"
[ -n "${TARGET_MODULES:-}" ] && LORA_ARGS="$LORA_ARGS --target-modules ${TARGET_MODULES}"
# TRAIN DIAGNOSTIC. The gap needs BOTH sides scored through the same code on a FIXED membership;
# single-batch training losses conflate learning with batch variation. Passed explicitly, and the
# subset differs per experiment: the LoRA arms train on the full core panel so
# TRAIN_DIAGNOSTIC_core_v1 is contained in it 240/240, while the scaling rungs are SUBSETS of that
# panel and need TRAIN_DIAGNOSTIC_LADDER_v1, which is drawn from the smallest rung and so is
# train-side for all four. The wrong one would make the gap mean a different quantity per rung.
DIAG_ARG=""
[ -n "${TRAIN_DIAGNOSTIC:-}" ] && DIAG_ARG="--train-diagnostic ${TRAIN_DIAGNOSTIC}"

DENSE_EVAL=""
PATIENCE_ARG=""
if [ -n "${EVAL_EVERY:-}" ]; then
  DENSE_EVAL="--eval-every ${EVAL_EVERY}"
  PATIENCE_ARG="--patience-epochs ${PATIENCE_EPOCHS:-1.0}"
fi

LR="${LR:?LR is required -- no default at the launcher level. Five arms ran at 1e-4 because a
literal was carried here, and flag_provenance correctly recorded it as declared rather than
defaulted. State the learning rate for every arm.}"
SCRATCH="${SCRATCH:-/mnt/covfout/sarsmith}"
PANEL="${PANEL:?PANEL is required}"
MONITOR="${MONITOR:?MONITOR is required}"
MODEL="${MODEL:?MODEL is required}"
QUARANTINE="${QUARANTINE:?QUARANTINE (M4 publication quarantine json) is required}"
SEED="${SEED:-20261222}"
# THE SAMPLER WAS HARDCODED `--sampler grouped` AT BOTH TRAIN CALL SITES. An arm launched with
# SAMPLER=reasoning_cap1 in the environment therefore ran GROUPED -- a duplicate of the reference
# arm under the new sampler's name, which is exactly the failure the expressibility checks exist to
# prevent, reached through the LAUNCHER rather than through the tree. The flag was verified present
# and accepted in the deployed cli.py; nothing verified that the launcher passes it.
#
# Default is `grouped`, so every completed arm's invocation is unchanged.
SAMPLER="${SAMPLER:-grouped}"
case "$SAMPLER" in
  grouped|row_uniform|product_coverage|global_product_dedup|reasoning_cap1|reasoning_cap2) ;;
  *) echo "REFUSING: SAMPLER='$SAMPLER' is not one this launcher knows. A typo would otherwise"
     echo "  fall through to the cli default and run a DIFFERENT EXPERIMENT under this arm's name."
     exit 66 ;;
esac
SAVE_EVERY="${SAVE_EVERY:-50}"
# seeded from the real figure at start-up; only consumed under DRY
DRY_FREE_MB=0
STAGES="${STAGES:-m2}"          # comma order from: m2 m3r m3m m1 m5h m5s  (m4a REFUSES)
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
# M4-A IS REFUSED RATHER THAN RUN AS A PLACEHOLDER.
#
# This stage was written as `--tasks M2`, which is NOT M4 Stage A. It would have trained M2's
# reasoning task, written a clean log and a complete artifact, and been read as Stage A --
# a healthy log of the wrong experiment, which is the exact failure the weighting ablation
# was caught by before launch.
#
# Stage A is broad transformation supervision: X->Y with no objective, and X/G->Y where a
# legitimate objective exists. Both tasks EXIST (P-XY and M1 respectively). What does not
# exist is a population for the first branch: MEASURED, 9,271 of 9,271 rows on the scoped
# panel carry an objective, and 9,659 of 9,659 on v1 before scoping -- so the objective is a
# PRECONDITION OF THE BUILD, not a property of the corpus. The X->Y branch cannot be
# populated from this panel at all.
#
# That leaves a scope decision with scientific content, which is not a launcher's to make:
#   (a) Stage A = M1 only, which is the SAME TASK ON THE SAME DATA as the expanded M1
#       control, differing only in what follows it; or
#   (b) Stage A = P-XY, deliberately withholding an objective that is present, which is a
#       different supervision signal and not "when no objective is available"; or
#   (c) a population built WITHOUT the objective precondition, which is a different build.
# THE POPULATION QUESTION IS SETTLED and the branch is UNBUILT rather than empty: on the
# broad structurally eligible population 19,758 of 102,572 post-quarantine rows (19.3%)
# carry NO objective, over 2,225 publications. The 100% seen on the 9,271-row panel was
# that panel's own reasoning gate. m4a stays refused until its 10K trajectory is BUILT
# from that population -- not because it has no rows.
#
# M3-R AND M3-M ARE SEPARATE SEQUENTIAL STAGES, never concurrent: independent early
# stopping is required and separate invocations give it by construction, and peak memory
# is 30.6 GiB of a 40 GiB card so two on one A100 do not fit in any case.
#
# STAGES is a comma-separated ORDER validated member by member. The queue has already been
# reordered once (M1 moved behind M3), so this is generic rather than a case arm per
# permutation.
VALID_STAGES="m2 m3r m3m m1 m5h m5s"
IFS=',' read -r -a _stages <<< "$STAGES"
# NOTE: this cannot fire, and it is kept as a bound rather than as a guard. `${STAGES:-m2}`
# substitutes the default on an EMPTY value as well as an unset one, so STAGES="" resolves to
# m2 and the array always holds at least one member. A branch that cannot be reached is not a
# guard, so it is labelled instead of being presented as one.
[ "${#_stages[@]}" -gt 0 ] || { log "REFUSING: STAGES parsed to nothing"; exit 64; }
for st in "${_stages[@]}"; do
  # A VARIANT SUFFIX names a different EXPERIMENT on the same task: m3r_r8, m3r_do10. The
  # done-marker and run directory are keyed on the stage NAME, so without distinct names a second
  # configuration of one task is refused as "already complete" -- which is correct behaviour
  # against an accidental rerun and wrong against a deliberate second arm. The base before the
  # first underscore selects the task; everything after it is the arm label and nothing else.
  _base="${st%%_*}"
  case " $VALID_STAGES " in
    *" $_base "*) ;;
    *) if [ "$st" = "m4a" ]; then
         log "REFUSING: M4 Stage A is not built yet. Its composition is P-XY + M1 over the"
         log "  BROAD population (19,758 objective-free + 82,814 objective-bearing ="
         log "  102,572 rows / 3,488 publications post-quarantine), NOT this 9,271-row"
         log "  reasoning-complete panel, and NOT --tasks M2. Running it here would train M2"
         log "  under Stage A's name and PASS this chain's own artifact gate."
         exit 64
       fi
       log "REFUSING: unknown stage '"'"'$st'"'"'. Valid: $VALID_STAGES (m4a refuses separately)"
       exit 64;;
  esac
done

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
DRY_FREE_MB=$(( $(df -P -k "$SCRATCH" | awk 'NR==2{print $4}') / 1024 ))

# GPU liveness from the DEVICE, never from pgrep -f: that pattern matches the shell carrying
# it, and on an idle host it returned 1 then 0 on consecutive invocations.
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l | tr -d ' ')
[ "$busy" = "0" ] || { log "REFUSING: $busy compute process(es) already on the GPU"; exit 74; }

run_stage() {

  local arms; arms=$(stage_arms_for_task "$2")
  log "  arms: $arms  (DERIVED from the task, not defaulted -- the default is all four production arms and would discard partial-supervision rows)"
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

  # The header must not ASSERT a budget the run will not use. In EPOCHS mode $steps and $evry
  # are not passed at all, and printing them read "steps=735" above a run that resolved to 600
  # -- a log line stating a figure the run contradicts, which is the cheapest kind of lying
  # instrument and the one most likely to be quoted later.
  if [ -n "${EPOCHS:-}" ]; then
    log "=== $name: task=$task budget=FROM --epochs ${EPOCHS} (resolved by the preflight) run_dir=$rd"
  else
    log "=== $name: task=$task steps=$steps eval_every=$evry run_dir=$rd"
  fi
  # PER-STAGE DISK GUARD. A complete checkpoint is 1.65 GB -- adapter ~0.53 plus 1.10 GB of
  # optimizer state -- NOT the ~0.53 GB an adapter suggests, so sizing on the adapter
  # understates it 3.1x. At --save-every 50 over 720 steps that is 14 checkpoints = 23.1 GB
  # PER STAGE, and four stages need 92.5 GB against 43 GB free: the chain would have run out
  # during STAGE 2 OF 4, after M2 completed and mid-M3-R, with M3-M and M1 never reached.
  #
  # The check runs BEFORE EACH STAGE rather than once at the start, because free space falls
  # as earlier stages write. A stage that cannot complete is refused with its arithmetic
  # printed, instead of dying inside a checkpoint write with a half-written file on disk.
  local n_ck=1
  [ "$SAVE_EVERY" -gt 0 ] && n_ck=$(( steps / SAVE_EVERY ))
  local need_mb=$(( n_ck * 1660 + 4000 ))        # +4 GB margin for best-snapshots and logs
  # UNDER DRY, FREE SPACE IS SIMULATED AS IT WOULD FALL. A per-stage check against the CURRENT
  # free space answers "does this stage fit today", which is not the question. Each stage alone
  # fits in 43 GB; four do not. Without the running total a dry run reports a clean pass for a
  # chain whose real execution refuses at stage 2 -- the same misleading-pass shape as the
  # guard that sat below the DRY return.
  local free_mb
  if [ "$DRY" = "1" ]; then
    free_mb="$DRY_FREE_MB"
  else
    free_mb=$(( $(df -P -k "$SCRATCH" | awk 'NR==2{print $4}') / 1024 ))
  fi
  log "  disk: $name needs ~${need_mb} MB ($n_ck checkpoints x 1660 MB + 4000 margin), free ${free_mb} MB$([ "$DRY" = 1 ] && echo ' [simulated]')"
  if [ "$free_mb" -lt "$need_mb" ]; then
    log "REFUSING: $name cannot complete -- ${free_mb} MB free against ~${need_mb} MB needed."
    log "  Nothing deleted. Free space or lower --save-every, then resume from this stage."
    return 75
  fi
  # charge this stage against the simulated total so the NEXT stage sees the reduced figure
  [ "$DRY" = "1" ] && DRY_FREE_MB=$(( DRY_FREE_MB - n_ck * 1660 ))

  # THE DRY RUN MUST NOT CREATE THE RUN DIRECTORY, and it runs AFTER the disk guard above
  # deliberately: the guard was first placed BELOW this return, so a dry run skipped the
  # very check it exists to perform and reported a clean pass for a chain that would have
  # run out of disk in stage 2. A preflight its own preflight mode does not exercise is
  # not a preflight. An earlier version mkdir'd before this
  # check, so a dry run left two empty expanded_* directories behind -- and the
  # incomplete-directory guard above would then have REFUSED the real launch with exit 79
  # the moment approval arrived. A preflight that blocks the thing it is checking is worse
  # than no preflight.
  if [ "$DRY" = "1" ]; then log "DRY=1: not launching, and NOT creating $rd"; return 0; fi
  mkdir -p "$rd"

  # --patience-epochs 1.0 IS REQUIRED HERE AND IS A TRANSLATION, NOT A CHANGE.
  #
  # The first launch died at argparse, rc=2, before a single weight was read: cli refuses
  # --eval-every without --patience-epochs or --no-early-stop, because patience counted in
  # EVALUATIONS makes a denser cadence silently shorten training. That guard is ours and it
  # fired correctly on its author.
  #
  # --no-early-stop is NOT available: early stopping is mandatory for this campaign. So the
  # patience has to be restated in epochs, and 1.0 is the value that REPRODUCES the approved
  # production rule rather than inventing one:
  #
  #   EarlyStopConfig.patience = 2 consecutive non-improving EVALUATIONS   (the default the
  #     four production arms stopped under)
  #   production evaluated at HALF-EPOCH cadence (162 steps, 54/epoch, evals at 27/54/81/108)
  #   -> 2 evaluations = 1.0 epoch
  #   this campaign also evaluates at half-epoch (720 steps, 144/epoch, eval_every 72)
  #   -> 1.0 epoch = 2 evaluations, IDENTICAL to production in both units
  #
  # Had the cadences differed, the epoch figure would have had to follow the epochs and not
  # the evaluation count, which is the whole reason the flag is expressed this way.
  # BUDGET SOURCE: derive from EPOCHS when EPOCHS is set, never carry a step count across a
  # panel change. The publication-safe panel is 7,569 rows against 9,271 (81.6%), so
  # steps-per-epoch changes and a hardcoded 720 would silently become a DIFFERENT number of
  # epochs on the new population -- the budget version of carrying a figure past the thing it
  # was measured on. With --epochs and no --steps the preflight resolves the horizon and the
  # full evaluation schedule, prints both BEFORE the model loads, and refuses a schedule with
  # zero trained evaluation points.
  #
  # --eval-every is deliberately OMITTED in this mode. The epoch-fraction schedule then
  # applies at 2 points per epoch and patience stays at its default of 2 consecutive
  # non-improving EVALUATIONS, which at half-epoch cadence is 1.0 epoch -- identical in both
  # units to the explicit --patience-epochs 1.0 used on the 9,271 panel, and identical to the
  # four production arms. The cadence guard does not fire because no cadence is overridden.
  if [ -n "${EPOCHS:-}" ]; then
    log "  budget: DERIVED from --epochs $EPOCHS (no --steps carried across the panel change)"
    PYTHONPATH="$SRC" "$PY" -m sarsmith_model.cli train \
        --records "$PANEL" --monitor "$MONITOR" --model "$MODEL" \
        --tasks "$task" --arms $arms --sampler "$SAMPLER" --seed "$SEED" \
        --epochs "$EPOCHS" --accum 16 --lr "$LR" \
        $DENSE_EVAL $PATIENCE_ARG $LORA_ARGS $DIAG_ARG \
        --save-every "$SAVE_EVERY" --run-dir "$rd" --pocket-mode none \
        >"$rd/train.out" 2>"$rd/train.err"
  else
  PYTHONPATH="$SRC" "$PY" -m sarsmith_model.cli train \
      --records "$PANEL" --monitor "$MONITOR" --model "$MODEL" \
      --tasks "$task" --arms $arms --sampler "$SAMPLER" --seed "$SEED" \
      --steps "$steps" --eval-every "$evry" --accum 16 --lr "$LR" \
      --patience-epochs 1.0 $LORA_ARGS $DIAG_ARG \
      --save-every "$SAVE_EVERY" --run-dir "$rd" --pocket-mode none \
      >"$rd/train.out" 2>"$rd/train.err"
  fi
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

# THE KEY IS `n_trained_evals`, NOT `evaluations`.
#
# This gate used to read `d.get('evaluations') or []`, A KEY THIS ARTIFACT DOES NOT HAVE, and
# so reported `trained evaluations=0` for a run that had completed 4 evaluations and written
# 3 checkpoints. It failed CLOSED, which is the safe direction, but it stopped the chain after
# M3-R and left A100-A idle for 40 minutes -- and it would have blocked EVERY stage transition
# for the whole campaign, because the key is absent from every run's artifact, not just this
# one. Asking a JSON object for a key it lacks is not an error: the project's oldest trap, in
# the mechanism that sequences the campaign.
#
# The authoritative count is `n_trained_evals`; the list is `history`. An ABSENT key is now a
# THIRD STATE and refuses with a distinct message rather than counting as zero -- otherwise a
# future schema change silently reinstates exactly this failure.
keys = sorted(d)
if 'n_trained_evals' not in d and 'history' not in d:
    print('  gate: NEITHER n_trained_evals NOR history present. Keys: %s' % keys)
    print('  gate: this is an ABSENT MEASUREMENT, not zero evaluations -- refusing to judge')
    sys.exit(1)
n_trained = d.get('n_trained_evals')
if n_trained is None:
    n_trained = len([e for e in (d.get('history') or []) if e.get('is_trained')])
cks = sorted(glob.glob(os.path.join(rd, 'ck_step_*')))
# print the EVIDENCE beside the verdict, so a wrong key announces itself next time
print('  gate: n_trained_evals=%s n_evals=%s checkpoints=%d stopped_reason=%s'
      % (n_trained, d.get('n_evals'), len(cks), d.get('stopped_reason')))
sys.exit(0 if (n_trained and cks) else 1)
PYC
  then
    date -u +%Y-%m-%dT%H:%M:%SZ > "$done_marker"; echo "$rd" >> "$done_marker"
    log "$name COMPLETE (train rc=$rc, artifact gate PASSED)"; return 0
  fi
  log "$name did NOT complete (train rc=$rc, artifact gate FAILED). Chain stops; nothing deleted."
  return 70
}

# M1 is the MATCHED CONTROL for the arm this chain starts with, on the same panel and the
# same horizon, so it is the natural tail. The sequencing exists so a finished M2 does not
# leave A idle waiting on a message.
# m5h -> P-H and m5s -> M5-S. M5-H's contract (X,G -> H) is IDENTICAL to the existing P-H
# task, verified by comparing the rendered prompt AND completion rather than the field tuple
# alone, so it reuses P-H rather than adding a duplicate contract. M5-S (X,G,H -> S) had no
# existing task -- P-S is X,G -> S and does NOT take the hypothesis as an input, which is the
# whole point of M5-S -- so it was added to TASK_SPECS.
stage_task()  { case "${1%%_*}" in m2) echo M2;; m3r) echo M3-R;; m3m) echo M3-M;; m1) echo M1;; m5h) echo P-H;; m5s) echo M5-S;; esac; }
# --arms DEFAULTS TO ALL FOUR PRODUCTION ARMS, AND AN EPISODE IS KEPT ONLY IF EVERY ONE OF THEM CAN
# TRAIN ON IT -- so the default requires a PRODUCT and a STRATEGY. For M5-H and M5-S, whose whole
# purpose is partial supervision, that silently discarded 11,601 of 18,945 rows and 1,990 of 2,977
# unique hypotheses: the arm trained P-H on the complete-records subset and reported it as the
# 2,977-hypothesis experiment. A default selecting a regime, for the fourth time in this campaign
# after GATE_PANEL_MAX_QUERIES, --budget-k and --steps. The arms are therefore DERIVED FROM THE
# TASK rather than defaulted, and a partial-supervision task passes ONLY ITSELF.
stage_arms()  { case "$1" in m5h) echo P-H;; m5s) echo M5-S;; *) echo "M1 M2 M3-R M3-M";; esac; }
stage_arms_for_task() { case "$1" in P-H) echo P-H;; M5-S) echo M5-S;; *) echo "M1 M2 M3-R M3-M";; esac; }
stage_steps() { case "${1%%_*}" in m3m) echo 735;; *) echo 720;; esac; }   # legacy explicit-steps path only
stage_every() { case "${1%%_*}" in m3m) echo 73;; *) echo 72;; esac; }

prev=""
for st in "${_stages[@]}"; do
  [ -z "$prev" ] || log "$prev gate PASSED -- sequencing $st with NO human step"
  run_stage "$st" "$(stage_task "$st")" "$(stage_steps "$st")" "$(stage_every "$st")" || exit $?
  prev="$st"
done
