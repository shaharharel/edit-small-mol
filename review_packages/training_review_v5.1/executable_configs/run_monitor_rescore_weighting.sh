#!/usr/bin/env bash
# Per-field re-score of the WEIGHTING ABLATION checkpoints on the 240-row monitor panel.
#
# THIS IS AN EVAL. No optimizer, no update, no checkpoint written.
#
# Sibling of run_monitor_rescore.sh, which covers the four production arms. This one covers
# the three static-weighting arms, whose minima differ by only 2.1%:
#
#     REF grouped      1.0 1.0 1.0 1.0    min 1.308601 @52
#     balanced         0.5 0.5 1.0 0.1    min 1.324207 @52
#     structure-only   1.0 1.0 1.0 0.1    min 1.336066 @52     (on A, started separately)
#
# A 2.1% spread on one seed per arm is a POINT ESTIMATE. This re-score exists to supply the
# per-publication values that a paired clustered bootstrap needs; it does not by itself make
# the ordering a result.
#
# THE ARMS ARE COMPARABLE BECAUSE THE MONITOR IS PINNED at the reference field weights. Had
# the monitor followed the training weights, each arm would have been scored by a differently
# weighted average of its own objective, and a lower number could mean a better model or just
# a different ruler. That is why --field-weight does not touch the monitor.
#
# --expect IS DERIVED, NEVER TRANSCRIBED. Each checkpoint's expected aggregate is read out of
# that arm's own early_stopping.json by matching the snapshot path the run recorded. A
# hand-copied expectation would make the control a test of my typing; derived, a mismatch can
# only mean the re-score and the training run disagree. Checkpoints that were never eval
# points carry no expectation and report the third state (null), not False.
set -uo pipefail

RUNS=${RUNS:-/mnt/bescratch}
MONITOR=${MONITOR:-/mnt/covfout/sarsmith_e1/panels/monitor_only_v3.jsonl}
OUT=${OUT:-/mnt/bescratch/covf_v93_rescore_weighting}
MODEL=${MODEL:-/mnt/bescratch/_lm_ckpt/OpenDFM__ChemDFM-v2.0-14B}
PY=${PY:-$HOME/miniconda3/envs/quris/bin/python}
CODE=${CODE:-/mnt/bescratch/sarsmith_code_20261226_rescore}

# arm_label:run_dir_name  -- edit here, not in the body
ARMS=${ARMS:-"reference:covf_v93_p4_grouped balanced:covf_v93_ablation_B"}

[ -f "$MONITOR" ] || { echo "FATAL: monitor panel absent: $MONITOR" >&2; exit 71; }
[ -d "$MODEL" ]   || { echo "FATAL: backbone absent: $MODEL" >&2; exit 72; }
[ -d "$CODE" ]    || { echo "FATAL: deployed code absent: $CODE" >&2; exit 73; }
AVAIL=$(df -BG --output=avail "$(dirname "$OUT")" 2>/dev/null | tail -1 | tr -dc '0-9')
[ -n "$AVAIL" ] && [ "$AVAIL" -lt 3 ] && { echo "FATAL: <3G free on $(dirname "$OUT")" >&2; exit 74; }

cd "$CODE" || exit 73
export PYTHONPATH=src
mkdir -p "$OUT"

# Refuse to start if a trainer is running: this is an eval and must not contend for the GPU
# with ordered training work. nvidia-smi is read rather than pgrep, because `pgrep -f` matches
# the shell carrying the pattern and has returned 1 then 0 on the same idle host.
BUSY=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
[ "$BUSY" -gt 0 ] && { echo "FATAL: $BUSY compute process(es) already on the GPU" >&2; exit 75; }

for spec in $ARMS; do
  label="${spec%%:*}"; dirname_="${spec##*:}"
  R=$(ls -d "$RUNS/$dirname_"/*/ 2>/dev/null | head -1)
  [ -n "$R" ] || { echo "SKIP $label: no run dir under $RUNS/$dirname_" >&2; continue; }
  [ -f "$R/early_stopping.json" ] || { echo "SKIP $label: no early_stopping.json" >&2; continue; }

  # Build the checkpoint list and the matching expectations from the arm's own log.
  mapfile -t PAIRS < <("$PY" - "$R" <<'PYEOF'
import json, os, sys
R = sys.argv[1]
hist = json.load(open(os.path.join(R, 'early_stopping.json')))['history']
by_ckpt = {}
for e in hist:
    c = e.get('ckpt')
    if c:
        by_ckpt[os.path.basename(c.rstrip('/'))] = e['value']
# frozen first: step 0 is scored through the identical path (fresh adapter, B=0 = identity)
frozen = next((e['value'] for e in hist if not e.get('ckpt')), None)
print('frozen\t%s' % ('%.6f' % frozen if frozen is not None else 'none'))
for name in sorted(by_ckpt):
    print('%s\t%.6f' % (os.path.join(R, name), by_ckpt[name]))
PYEOF
)
  CKS=(); EXPS=()
  for line in "${PAIRS[@]}"; do
    CKS+=("${line%%$'\t'*}"); EXPS+=("${line##*$'\t'}")
  done
  echo "=== $label: ${#CKS[@]} checkpoints, expectations derived from its own log ==="
  printf '    %s\n' "${CKS[@]##*/}" | paste -sd' ' -
  "$PY" -m sarsmith_model.cli monitor-score \
      --model "$MODEL" --monitor "$MONITOR" --run-dir "$OUT/$label" \
      --tasks M2 --arms M1 M2 M3-R M3-M --pocket-mode none \
      --checkpoints "${CKS[@]}" --expect "${EXPS[@]}" \
      --out "$OUT/${label}_fieldpaper.json" 2>&1 | tail -6
  echo
done
echo "=== outputs ==="
ls -la "$OUT" 2>/dev/null
