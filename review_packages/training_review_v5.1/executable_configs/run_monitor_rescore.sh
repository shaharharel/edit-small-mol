#!/usr/bin/env bash
# Per-field re-score of the EXISTING v9.3 checkpoints on the 240-row monitor panel.
#
# THIS IS AN EVAL. No optimizer, no update, no checkpoint written. ~1 GPU-hour.
#
# It exists to make item 4 free: once per-field validation losses are recorded for every
# checkpoint, the whole family of selection criteria -- equal-field, content-only,
# product-only, balanced -- is an OFFLINE recomputation over one set of measurements
# instead of one training run each.
#
# THE CONTROL IS THE POINT. --expect carries the aggregate monitor value that training
# ITSELF recorded for each checkpoint, read out of each arm's early_stopping.json
# history. If a re-score does not reproduce its recorded value, the per-field
# decomposition describes something other than the objective that selected these
# checkpoints, and the report says so rather than publishing numbers that look fine.
# 'none' marks a checkpoint with NO recorded value -- the save-every checkpoints at 40
# and 80 were never evaluation points -- stated explicitly so an uncontrolled checkpoint
# is never mistaken for one that passed.
#
# STEP 81 EXISTS AS A CHECKPOINT ONLY FOR M1. The step-81 monitor VALUE is recorded for
# all four arms (M1 0.249526, M2 1.420430, M3-R 1.771405, M3-M 0.234412), so the dip
# itself is measured; what cannot be decomposed per field for M2/M3-R/M3-M is that step,
# because no checkpoint was written. Step 80 is one update earlier and is NOT step 81:
# where it is used it must be labelled a proxy in the curve itself.
set -euo pipefail

CODE=${CODE:-/mnt/bescratch/sarsmith_code}
MODEL=${MODEL:-/mnt/bescratch/_lm_ckpt/OpenDFM__ChemDFM-v2.0-14B}
RUNS=${RUNS:-/mnt/bescratch/covf_v93_runs}
MONITOR=${MONITOR:-/mnt/covfout/sarsmith_e1/panels/monitor_only_v3.jsonl}
OUT=${OUT:-/mnt/bescratch/covf_v93_rescore}
PY=${PY:-$HOME/miniconda3/envs/quris/bin/python}

for p in "$MODEL" "$MONITOR" "$CODE/src/sarsmith_model/cli.py"; do
  [ -e "$p" ] || { echo "REFUSING: missing $p" >&2; exit 71; }
done
free_gb=$(df -BG --output=avail /mnt/bescratch | tail -1 | tr -dc '0-9')
[ "${free_gb:-0}" -ge 5 ] || { echo "REFUSING: only ${free_gb}G free on /mnt/bescratch" >&2; exit 72; }

mkdir -p "$OUT"
cd "$CODE"
export PYTHONPATH=src

# The op must exist in the deployed checkout. A launcher that discovers this at the
# model-loading step has already spent several minutes of GPU on an argparse error.
#
# This MUST run after the `cd` and the PYTHONPATH export above. It previously sat before
# them, so `-m sarsmith_model.cli` was unresolvable no matter what the checkout contained
# and the guard refused a correctly deployed tree -- `monitor-score` was present in
# cli.py and the same command succeeded by hand. A preflight that runs in a different
# environment than the run it gates is not a preflight: it answers a question about its
# own environment and reports it as a fact about the code.
"$PY" -m sarsmith_model.cli monitor-score --help >/dev/null 2>&1 || {
  echo "REFUSING: the deployed cli has no 'monitor-score' op -- deploy the code first" >&2
  exit 73; }

# arm | task | checkpoints | recorded values ('none' = never an evaluation point)
run_arm () {
  local arm="$1" task="$2"; shift 2
  local cks=() exp=()
  while [ "$1" != "--" ]; do cks+=("$1"); shift; done; shift
  exp=("$@")
  echo "=== $arm ($task): ${#cks[@]} checkpoints ==="
  "$PY" -m sarsmith_model.cli monitor-score \
    --model "$MODEL" --monitor "$MONITOR" --run-dir "$OUT/$arm" \
    --tasks "$task" --arms M1 M2 M3-R M3-M --pocket-mode none \
    --rank 32 --alpha 64 --dropout 0.05 --dtype bfloat16 --device-map cuda:0 \
    --max-len 2048 --seed 20261222 \
    --checkpoints "${cks[@]}" --expect "${exp[@]}" 2>&1 | tee "$OUT/$arm.log"
}

run_arm m1 M1 \
  frozen "$RUNS/m1/snapshot_best_step_000027" "$RUNS/m1/ck_step_000040" \
  "$RUNS/m1/ck_step_000080" "$RUNS/m1/ck_step_000081" \
  -- 1.310163 0.236983 none none 0.249526

for arm in m2 m3r m3m; do
  case "$arm" in
    m2)  task=M2;    v0=1.771160; v27=1.336444; v54=1.313960; v108=1.372363 ;;
    m3r) task=M3-R;  v0=2.152441; v27=1.635840; v54=1.614041; v108=1.690153 ;;
    m3m) task=M3-M;  v0=0.581791; v27=0.229391; v54=0.219998; v108=0.226406 ;;
  esac
  run_arm "$arm" "$task" \
    frozen "$RUNS/$arm/snapshot_best_step_000027" "$RUNS/$arm/snapshot_best_step_000054" \
    "$RUNS/$arm/ck_step_000040" "$RUNS/$arm/ck_step_000080" "$RUNS/$arm/ck_step_000108" \
    -- "$v0" "$v27" "$v54" none none "$v108"
done

echo
echo "=== control summary ==="
"$PY" - <<'PYEOF'
import glob, json, os
bad, nocontrol, ok = [], [], 0
for f in sorted(glob.glob(os.environ.get('OUT', '/mnt/bescratch/covf_v93_rescore') +
                          '/*/MONITOR_RESCORE_*.json')):
    d = json.load(open(f))
    for c in d['checkpoints']:
        r = c.get('control_reproduces_recorded_value')
        if r is True:
            ok += 1
        elif r is False:
            bad.append('%s/%s delta %.3e' % (d['task'], c['label'],
                                             c['abs_error_vs_recorded']))
        else:
            nocontrol.append('%s/%s' % (d['task'], c['label']))
print('reproduced: %d | NO CONTROL (expected, steps 40/80): %d | FAILED: %d'
      % (ok, len(nocontrol), len(bad)))
for b in bad:
    print('  FAILED', b)
PYEOF
