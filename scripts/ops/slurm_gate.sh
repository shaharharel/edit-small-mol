#!/bin/bash
# slurm_gate.sh -- run a gate payload so a SCIENTIFIC failure cannot exit 0.
#
# WHY THIS EXISTS
#   Test 4C (BIU job 41794407) was used as an `afterok:` dependency for two
#   generation arrays. Its batch script was:
#
#       set -uo pipefail          # note: no -e
#       "$PY" t4c_gpu.py
#       echo "== rc_t4c=$? =="    # LAST command -> the job's exit status
#
#   t4c_gpu.py asserts real properties (bf16 relative error, frozen params not
#   moving, adapter reload preserving logits). Every one of those can fail and the
#   JOB STILL EXITS 0, because without `set -e` the script continues and the final
#   `echo` succeeds. `afterok` reads the exit status, so the gate tested whether 4C
#   FINISHED, never whether it PASSED. 4C did pass -- verified from its log, not its
#   status -- so nothing was lost, but the dependency could not have told us either way.
#
#   A dependency gate that cannot fail is not a gate.
#
# WHAT THIS ENFORCES (all must hold, or a distinct non-zero code is returned)
#   70  payload exited non-zero
#   71  required success marker absent from the output
#   72  a Traceback or AssertionError appeared in the output
#   73  payload is missing or not readable
#   74  output log could not be written (a verdict with no evidence is not a verdict)
#
# USAGE
#   slurm_gate.sh --payload <cmd...> [--marker STR] [--log PATH]
#   slurm_gate.sh --marker T4C_ALL_PASS --log x.log --payload python t4c_gpu.py
#
# NOTE ON PIPES: the payload is NOT piped anywhere. `cmd | tee` would make $? the
# status of `tee`, which is the PIPESTATUS trap this repo has hit more than once.
set -uo pipefail

MARKER=""; LOG=""; PAYLOAD=()
while [ $# -gt 0 ]; do
  case "$1" in
    --marker) MARKER="${2:-}"; shift 2 ;;
    --log)    LOG="${2:-}";    shift 2 ;;
    --payload) shift; PAYLOAD=("$@"); break ;;
    *) echo "slurm_gate: unknown argument: $1" >&2; exit 64 ;;
  esac
done

if [ "${#PAYLOAD[@]}" -eq 0 ]; then
  echo "slurm_gate: no --payload given" >&2; exit 64
fi
if [ -z "$LOG" ]; then LOG="$(mktemp -t slurm_gate.XXXXXX)"; fi
if ! : > "$LOG" 2>/dev/null; then
  echo "slurm_gate: REFUSING -- cannot write log at $LOG; a verdict with no evidence is not a verdict" >&2
  exit 74
fi

echo "slurm_gate: payload: ${PAYLOAD[*]}"
echo "slurm_gate: marker : ${MARKER:-<none required>}"
echo "slurm_gate: log    : $LOG"

# Run WITHOUT a pipe so $? is the payload's own status, then mirror to stdout.
"${PAYLOAD[@]}" > "$LOG" 2>&1
RC=$?
cat "$LOG"

# --- the verdict, with its evidence printed beside it ---
NTB=$(grep -c -E 'Traceback \(most recent call last\)|AssertionError' "$LOG" 2>/dev/null || true)
NTB=${NTB:-0}
if [ -n "$MARKER" ]; then
  NMK=$(grep -c -F -- "$MARKER" "$LOG" 2>/dev/null || true); NMK=${NMK:-0}
else
  NMK="n/a"
fi
echo "slurm_gate: EVIDENCE payload_rc=$RC marker_hits=$NMK traceback_or_assert=$NTB log_bytes=$(wc -c < "$LOG" | tr -d ' ')"

if [ "$RC" -ne 0 ]; then
  echo "slurm_gate: FAIL -- payload exited $RC"; exit 70
fi
if [ "$NTB" -gt 0 ]; then
  echo "slurm_gate: FAIL -- payload exited 0 but its output carries a traceback/assertion"; exit 72
fi
if [ -n "$MARKER" ] && [ "$NMK" -eq 0 ]; then
  echo "slurm_gate: FAIL -- required success marker '$MARKER' absent (payload exited 0)"; exit 71
fi
echo "slurm_gate: PASS"
exit 0
