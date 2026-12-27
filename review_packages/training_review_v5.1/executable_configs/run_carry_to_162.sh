#!/usr/bin/env bash
# CARRY-TO-162: the diagnostic run nobody has observed -- a full cosine schedule.
#
# WHY, measured rather than argued:
#   - the LR never annealed in any production run: x0.95 at step 27, x0.78 at step 54,
#     so every checkpoint we have scored was trained at near-peak LR;
#   - M1 stopped at the earliest step its rule permits (min_epochs_before_stop 1.5);
#   - M1's product validation loss REGRESSES after selection: 0.5631 frozen, 0.4569 at
#     27, 0.4623 at 40, 0.4743 at 81.
# "Converged" has no evidence behind it. The stop rule firing is all that is demonstrated,
# and this run is what would distinguish the two.
#
# NOT an ablation and NOT the gated production launch: no training hyperparameter moves.
# Same LR, same accum, same precision, same panels, same arm. Only the STOPPING changes,
# and the evaluation gets denser.
#
# THE ENVIRONMENT IS SET UP BEFORE THE FIRST GUARD, deliberately. The re-score launcher
# ran its op-exists preflight before `export PYTHONPATH=src`, so the guard was
# unresolvable whatever the checkout held: it refused a correctly deployed tree and
# reported that as a fact about the code. A preflight that runs in a different
# environment than the run it gates answers a question about its own environment.
set -euo pipefail

CODE=${CODE:-/mnt/bescratch/sarsmith_code_20261226_carry162}
cd "$CODE"
export PYTHONPATH=src

MODEL=${MODEL:-/mnt/bescratch/_lm_ckpt/OpenDFM__ChemDFM-v2.0-14B}
PANELS=${PANELS:-/mnt/covfout/sarsmith_e1/panels}
FIT=${FIT:-$PANELS/fit_only_v3.jsonl}
MONITOR=${MONITOR:-$PANELS/monitor_only_v3.jsonl}
LR=${LR:-1e-4}
SAMPLER=${SAMPLER:-grouped}
# EXTRA passes run-specific flags through verbatim (the weighting ablations need
# --structure-weight and repeated --field-weight). Word-split deliberately via an array
# so each flag arrives as its own argv entry; an unquoted "$EXTRA" in the command would
# work by accident and break on any value containing a space.
EXTRA=${EXTRA:-}
read -r -a EXTRA_ARR <<< "$EXTRA"
STEPS=${STEPS:-0}            # 0 = derive from --epochs; required for row_uniform
# THE RUN DIR CARRIES THE LR, so two diagnostics can never land in the same directory.
# An immutable per-configuration dir is the cheap half of provenance; the fingerprint is
# the other half. Overwriting a previous arm's run dir would make its artifacts
# unattributable without any error being raised.
OUT=${OUT:-/mnt/bescratch/covf_v93_carry162_lr${LR}_${SAMPLER}}
PY=${PY:-$HOME/miniconda3/envs/quris/bin/python}
ARM=${ARM:-M1}
EVAL_EVERY=${EVAL_EVERY:-13}
SEEDS=${SEEDS:-"20261222 777"}      # data-order seeds; weight init stays on --seed
MIN_FREE_GB=${MIN_FREE_GB:-20}
# The writable root DIFFERS BY HOST: B has /mnt/bescratch, A has /mnt/covfout and no
# /mnt/bescratch at all. A disk check hardcoded to one host's path silently measures the
# wrong filesystem on the other -- or errors and takes the accept-path down with it.
SCRATCH=${SCRATCH:-$(dirname "$OUT")}

# ---- preflight, in the environment the run itself uses ----
# ARGUMENTS FIRST, ENVIRONMENT SECOND. An argument error is host-independent and costs
# nothing to detect, so it must not sit behind a check that can only run on one platform:
# the disk check uses `df -BG`, which is GNU-only, and on a BSD df it fails under
# `pipefail` with exit 64 -- taking every later guard down with it, including this one.
[ -n "$LR" ] || { echo "REFUSING: LR is empty" >&2; exit 76; }
# MATCHED OPTIMIZER BUDGET, MADE MECHANICAL.
# A grouped epoch is 849 PROMPT GROUPS; a row-uniform epoch is 3,647 ROWS. So --epochs 3
# means 162 steps under grouped and 684 under row-uniform -- a 4.2x larger budget wearing
# the same flag. Comparing those two would attribute a budget difference to the sampler.
# row_uniform therefore REFUSES to derive its length from --epochs and demands an explicit
# step count.
if [ "$SAMPLER" != "grouped" ] && [ "$STEPS" -eq 0 ]; then
  echo "REFUSING: --sampler $SAMPLER with STEPS=0 derives its length from --epochs, and" >&2
  echo "          AN EPOCH IS A DIFFERENT QUANTITY UNDER EVERY SAMPLER:" >&2
  echo "            grouped           849 prompts  -> 3 epochs = 162 steps" >&2
  echo "            row_uniform     3,647 rows     -> 3 epochs = 684 steps  (4.2x)" >&2
  echo "            product_coverage 3,467 products -> 3 epochs = 651 steps  (4.0x)" >&2
  echo "          Comparing those attributes a budget difference to the sampler." >&2
  echo "          Set STEPS explicitly to match the budget." >&2
  exit 79
fi

for p in "$MODEL" "$FIT" "$MONITOR" "$CODE/src/sarsmith_model/cli.py"; do
  [ -e "$p" ] || { echo "REFUSING: missing $p" >&2; exit 71; }
done
case "$FIT" in *matched_core_train_v3*|*matched_core_train_v1*)
  echo "REFUSING: $FIT is the PRE-SPLIT panel; fit_only_v3 is the training side" >&2
  exit 75 ;;
esac
[ -d "$SCRATCH" ] || { echo "REFUSING: scratch root $SCRATCH does not exist on this host" >&2; exit 77; }
free_gb=$(df -BG --output=avail "$SCRATCH" | tail -1 | tr -dc '0-9')
[ "${free_gb:-0}" -ge "$MIN_FREE_GB" ] || {
  echo "REFUSING: only ${free_gb}G free on $SCRATCH (need $MIN_FREE_GB)" >&2; exit 72; }
for flag in --no-early-stop --eval-every --data-seed; do
  "$PY" -m sarsmith_model.cli train --help 2>&1 | grep -q -- "$flag" || {
    echo "REFUSING: the deployed cli has no $flag -- deploy the code first" >&2; exit 73; }
done
# One heavy job at a time. READ THE MECHANISM -- the GPU's own compute-process list --
# not a pattern match on process names.
#
# The first version was `pgrep -fc "sarsmith_model.cli (train|infer)"`, which SELF-MATCHES:
# pgrep -f reads command lines, and the command line of the shell running the check
# contains the pattern. On an idle B (0 MiB in use) it returned 1 on one invocation and 0
# on the next -- so it is not "always refuses", it is WORSE: an instrument whose answer
# depends on how the remote shell was spawned rather than on whether a job is running. A
# false 1 refuses a free host with exit 74 and the refusal looks like a real busy host.
# (`pgrep -c` also prints 0 AND exits 1, which breaks an integer test on an idle host.)
#
# Measured both ways rather than asserted: the claim "this guard can only refuse" was my
# own and the second measurement contradicted it, which is why the comment says what was
# observed instead of what I first concluded.
#
# nvidia-smi's compute-apps list is the thing we actually care about: a process holding
# the GPU. It cannot match this script.
gpu_pids=$("$PY" -c "pass" 2>/dev/null; nvidia-smi --query-compute-apps=pid \
  --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -c . || true)
[ "${gpu_pids:-0}" -eq 0 ] || {
  echo "REFUSING: $gpu_pids process(es) already hold the GPU" >&2
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv >&2
  exit 74; }
echo "[preflight] OK  arm=$ARM lr=$LR sampler=$SAMPLER steps=$STEPS eval_every=$EVAL_EVERY seeds='$SEEDS' free=${free_gb}G"
[ -n "$EXTRA" ] && echo "[preflight] extra flags: ${EXTRA_ARR[*]}"
echo "[preflight] run dir: $OUT"

mkdir -p "$OUT"
for ds in $SEEDS; do
  run="$OUT/${ARM//-/}_dataseed_${ds}"
  # `tee -a`, never `tee`: a second invocation must not erase the first run's console
  # record. In the P4 double-dispatch the launcher's stdout was opened with `>` and run
  # 1's lines were lost outright; the result survived only because a different artifact
  # happened not to be rewritten.
  echo "=== carry-to-162: $ARM, data order seed $ds -> $run ==="
  "$PY" -m sarsmith_model.cli train \
    --model "$MODEL" --records "$FIT" --monitor "$MONITOR" --run-dir "$run" \
    --tasks "$ARM" --arms M1 M2 M3-R M3-M --sampler "$SAMPLER" --pocket-mode none \
    --exclude-disconnected \
    --rank 32 --alpha 64 --dropout 0.05 --lr "$LR" --accum 16 \
    --epochs 3 --steps "$STEPS" --warmup-frac 0.03 --clip 1.0 \
    --dtype bfloat16 --device-map cuda:0 \
    --seed 20261222 --data-seed "$ds" \
    --no-early-stop --eval-every "$EVAL_EVERY" \
    --save-every 40 "${EXTRA_ARR[@]}" 2>&1 | tee -a "$run.log"
  rc=${PIPESTATUS[0]}
  [ "$rc" -eq 0 ] || { echo "ARM $ARM seed $ds FAILED rc=$rc" >&2; exit 78; }
done

echo
echo "=== fingerprint check: every run must carry one ==="
"$PY" - <<'PYEOF'
import glob, json, os
root = os.environ.get('OUT', '/mnt/bescratch/covf_v93_carry162')
for f in sorted(glob.glob(root + '/*/resolved_config.json')):
    d = json.load(open(f))
    fp = d.get('source_fingerprint') or {}
    print('%-34s commit %s  code %s  data %s  eval_every %s  no_early_stop %s'
          % (os.path.basename(os.path.dirname(f)),
             (fp.get('git_commit') or 'NONE')[:12], fp.get('code_sha256'),
             (fp.get('data_files', {}).get('records', {}) or {}).get('sha256'),
             d.get('eval_every'), d.get('no_early_stop')))
    assert fp.get('code_sha256'), 'no source fingerprint in %s' % f
PYEOF
