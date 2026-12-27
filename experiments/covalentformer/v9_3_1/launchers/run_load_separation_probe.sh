#!/usr/bin/env bash
# run_load_separation_probe.sh -- separate MODEL LOAD from STEPPING, which no measurement in
# this campaign has managed.
#
# THIS PRODUCES A DISCARDABLE ARTIFACT. The adapter is not promoted, the generations are never
# scored, and the run directory is NOT any arm's panel directory. Nothing here is a result about
# any model; it is a timing measurement of our own pipeline.
#
# WHY IT IS NEWLY POSSIBLE. Revision 229d4e3 serializes per-attempt `runtime_s`, so
#
#     model load + fixed overhead  =  wall_seconds  -  SUM(per-attempt runtime_s)
#
# by subtraction. The earlier two-point solve on the GCP arms FAILED its own cross-check -- it
# implied -0.867 s/attempt, the wrong sign, because the 37% shard-to-shard spread exceeded the
# quantity being estimated. Subtraction needs no second point and no assumption of equal shards.
#
# WHAT IT DOES NOT DO. It does not measure batching. Batching at 2/4/8 CANNOT satisfy the
# adoption criterion: decode_direct re-seeds per attempt (inference.py:894 derive_seed per
# attempt, :635 manual_seed per call), while a batch draws every sequence's tokens from ONE
# advancing RNG state. Demonstrated on CPU: 0 of 4 attempts reproduce, and attempt 0 diverges at
# its second token although it is seeded identically. So batching is not a tuning question here
# and a speed number for it would describe a configuration we cannot adopt mid-campaign.
#
# TWO RUNS, not one: a single load is one observation. The BIU probe this morning descended
# monotonically from 50.09 s to ~11.3 s over 20 steps, where a median would have overstated the
# cost twofold -- so the per-attempt SERIES is reported, never a bare median.
set -uo pipefail

REV="${REV:?REV must be passed explicitly -- a default would silently select a revision}"
SRC="/mnt/covfout/sarsmith/src/${REV}/src"
BASE="/mnt/covfout/sarsmith/probe_load_separation"      # NOT an arm panel directory
MODEL="${MODEL:?MODEL must be passed explicitly}"
ADAPTER="${ADAPTER:?ADAPTER must be passed explicitly}"
TASK="${TASK:?TASK must be passed explicitly}"
QUERIES="${QUERIES:?QUERIES must be passed explicitly}"
K="${K:?K must be passed explicitly -- a default budget is not comparable to anything}"
# WHICH flag carries K is TASK-DEPENDENT and cli.py refuses the wrong one (verified: passing
# --budget-k for task M3-R was REFUSED in 4 s, before any weight was read, because it "would be
# silently ignored and the evidence would record the DEFAULT as though it were your budget").
# So the flag is REQUIRED here too: --k for the direct arms, --budget-k for the M3 chain.
KFLAG="${KFLAG:?KFLAG must be passed explicitly: --k for direct arms, --budget-k for the M3 chain}"
case "$KFLAG" in --k|--budget-k) ;; *) echo "REFUSED: KFLAG must be --k or --budget-k, got $KFLAG" >&2; exit 81;; esac
PY="${PY:-/home/shaharh_quris_ai/miniconda3/envs/quris/bin/python}"

[ -d "$SRC" ] || { echo "REFUSED: deployed revision absent: $SRC" >&2; exit 75; }
[ -s "$QUERIES" ] || { echo "REFUSED: queries file absent or empty: $QUERIES" >&2; exit 77; }
# The instrumentation is the whole point: refuse a revision that does not carry it.
grep -q tokens_generated "$SRC/sarsmith_model/cli.py" || {
  echo "REFUSED: $REV does not serialize per-attempt timing; the subtraction is impossible" >&2
  exit 76; }
PYTHONPATH="$SRC" "$PY" -m sarsmith_model.cli infer --help >/dev/null 2>&1 || {
  echo "REFUSED: cli infer --help fails in the deployed tree -- it would die after loading 28G" >&2
  exit 78; }

for RUN in 1 2; do
  RD="$BASE/run${RUN}_$(date -u +%Y%m%dT%H%M%SZ)"
  [ -e "$RD" ] && { echo "REFUSED: run dir exists, refusing to overwrite: $RD" >&2; exit 79; }
  mkdir -p "$RD"
  cat > "$RD/DISCARDABLE.txt" <<TXT
This directory is a TIMING PROBE and is discardable.
The adapter is not promoted. The generations are NEVER scored and must not enter any table.
Purpose: separate model load from stepping via wall - SUM(per-attempt runtime_s).
revision=$REV task=$TASK adapter=$ADAPTER K=$K queries=$QUERIES
TXT
  echo "=== run $RUN starting $(date -u +%H:%M:%SZ) UTC -> $RD ==="
  T0=$(date -u +%s)
  PYTHONPATH="$SRC" "$PY" -m sarsmith_model.cli infer \
      --model "$MODEL" --adapter "$ADAPTER" --tasks "$TASK" \
      --queries "$QUERIES" "$KFLAG" "$K" --run-dir "$RD" \
      > "$RD/infer.log" 2>&1
  RC=$?                                  # NOT piped: $? after a pipe is the pipe's, not ours
  T1=$(date -u +%s)
  echo "run $RUN rc=$RC wall_seconds=$((T1-T0))"
  echo "$((T1-T0))" > "$RD/WALL_SECONDS"
  [ "$RC" -eq 0 ] || { echo "run $RUN FAILED rc=$RC; see $RD/infer.log" >&2; exit 80; }
done
echo "=== both runs complete; derive load by subtraction from the artifacts ==="
