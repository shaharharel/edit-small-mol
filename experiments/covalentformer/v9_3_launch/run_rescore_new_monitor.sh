#!/usr/bin/env bash
# Re-score every surviving checkpoint on the NEW reasoning monitor.
#
# THIS IS AN EVAL. No optimizer, no update, no checkpoint written.
#
# IT REUSES `cli monitor-score`, WHICH CALLS monitor_value() -- the same function training calls.
# That function's own docstring says there is exactly one of it because "a control that exercises a
# different code path than the thing it is controlling is not a control". So this script changes only
# --monitor and writes to a separate output tree; it does not reimplement anything.
#
# THE --expect CONTROL CANNOT APPLY HERE AND IS PASSED AS 'none' FOR EVERY CHECKPOINT.
# The recorded values in each arm's early_stopping.json were measured on the OLD 240-row monitor.
# The new monitor is a DIFFERENT INSTRUMENT -- 240 distinct combinations against 39 for the reasoning
# arms, 100 publications against 24, and every old publication is historical TRAIN while every new one
# is historical VALIDATION. Passing the old recorded values as --expect would make the control FAIL on
# every checkpoint, which reads as a defect; worse, someone would "fix" it by loosening the tolerance.
# So the control is reported as not_applicable_new_instrument, which is a third state, not a pass.
#
# WHAT THE FROZEN REFERENCE IS FOR. step-0 frozen is included deliberately: without it no value on
# this monitor can be checked against the production backbone at all, and the frozen-value check is
# what has validated three relaunched arms. On the new monitor the frozen value is UNKNOWN until this
# run produces it -- it becomes the reference for everything measured here afterwards.
#
# NEVER RESTATE A HISTORICAL FIGURE AGAINST THIS MONITOR. Old-monitor and new-monitor values are
# reported side by side with their own denominators; they are two instruments, not two readings.
set -euo pipefail

CODE=${CODE:?set CODE to the deployed source root}
MODEL=${MODEL:?set MODEL to the backbone directory}
RUNS=${RUNS:?set RUNS to the run directory root}
MONITOR=${MONITOR:?set MONITOR to reasoning_monitor_v1.jsonl}
OUT=${OUT:?set OUT to a FRESH output directory}
PY=${PY:-$HOME/miniconda3/envs/quris/bin/python}
MONITOR_SHA=${MONITOR_SHA:-11a92b9a039f9b76}

for p in "$MODEL" "$MONITOR" "$CODE/src/sarsmith_model/cli.py"; do
  [ -e "$p" ] || { echo "REFUSING (77): absent input $p" >&2; exit 77; }
done

# The monitor is verified BY HASH on arrival. A file at the expected path is not the right file, and
# this campaign has already had a half-corpus reference nearly ship under a correct-looking name.
got=$(sha256sum "$MONITOR" | cut -c1-16)
[ "$got" = "$MONITOR_SHA" ] || {
  echo "REFUSING (75): monitor sha256 $got != expected $MONITOR_SHA" >&2; exit 75; }
rows=$(wc -l < "$MONITOR")
[ "$rows" -gt 0 ] || { echo "REFUSING (78): monitor has 0 rows" >&2; exit 78; }
echo "monitor verified: $MONITOR  sha16 $got  rows $rows"

# A fresh output tree: the OLD re-score must stay readable, because the side-by-side report needs it.
[ -e "$OUT" ] && { echo "REFUSING (79): $OUT exists. The previous re-score must stay intact -- the" \
  "side-by-side report reads it, and overwriting it would leave no old-monitor column." >&2; exit 79; }
mkdir -p "$OUT"

# --help in the DEPLOYED tree, so the job cannot die at argparse after loading 28 GB.
"$PY" -m sarsmith_model.cli monitor-score --help >/dev/null 2>&1 || {
  echo "REFUSING (76): the deployed cli has no 'monitor-score' op -- deploy the code first" >&2
  exit 76; }

run_arm () {
  local arm="$1" task="$2"; shift 2
  local cks=("$@") exp=()
  for _ in "${cks[@]}"; do exp+=("none"); done     # see the --expect note above
  echo "=== $arm ($task): ${#cks[@]} checkpoints, control not_applicable_new_instrument ==="
  "$PY" -m sarsmith_model.cli monitor-score \
    --model "$MODEL" --monitor "$MONITOR" --run-dir "$OUT/$arm" \
    --tasks "$task" --arms M1 M2 M3-R M3-M --pocket-mode none \
    --rank 32 --alpha 64 --dropout 0.05 --dtype bfloat16 --device-map cuda:0 \
    --max-len 2048 --seed 20261222 \
    --checkpoints "${cks[@]}" --expect "${exp[@]}" 2>&1 | tee "$OUT/$arm.log"
}

# frozen FIRST in every arm: it is the reference the rest of that arm's values are read against.
run_arm m1 M1 frozen \
  "$RUNS/m1/snapshot_best_step_000027" "$RUNS/m1/ck_step_000040" \
  "$RUNS/m1/ck_step_000080" "$RUNS/m1/ck_step_000081"

for arm in m2 m3r m3m; do
  case "$arm" in m2) task=M2 ;; m3r) task=M3-R ;; m3m) task=M3-M ;; esac
  run_arm "$arm" "$task" frozen \
    "$RUNS/$arm/snapshot_best_step_000027" "$RUNS/$arm/snapshot_best_step_000054" \
    "$RUNS/$arm/ck_step_000040" "$RUNS/$arm/ck_step_000080" "$RUNS/$arm/ck_step_000108"
done

# The expanded diagnostics, where they exist. Absent is REPORTED, never silently skipped.
for d in "$RUNS"/expanded_m3r* "$RUNS"/expanded_m3m*; do
  [ -d "$d" ] || { echo "   expanded run ABSENT (reported, not skipped): $d"; continue; }
  case "$(basename "$d")" in expanded_m3r*) task=M3-R ;; *) task=M3-M ;; esac
  mapfile -t cks < <(ls -d "$d"/snapshot_best_step_* "$d"/ck_step_* 2>/dev/null || true)
  [ ${#cks[@]} -gt 0 ] || { echo "   $d has NO checkpoints on disk (reported)"; continue; }
  run_arm "$(basename "$d")" "$task" frozen "${cks[@]}"
done

echo
echo "=== every control is not_applicable_new_instrument BY DESIGN -- see the header ==="
echo "=== per-paper values are in each MONITOR_RESCORE_*.json so the clustered intervals are"
echo "    exact arithmetic over those numbers rather than a second measurement ==="
