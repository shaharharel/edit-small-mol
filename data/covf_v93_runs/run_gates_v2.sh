#!/bin/bash
# v9.3 real-weight gate driver v2, A100-B. One heavy job at a time, sequential.
#
# Differences from v1, all of which came from v1 actually running:
#  * python -u. v1's gates.log was stdout-buffered and went ~10 minutes without a line
#    while the run was healthy, so the next person to look at it during a long M2 step
#    concludes the job died and may kill working work. The per-run train_log.jsonl was
#    the live signal; now both are.
#  * the REAL panel (overfit_v1.jsonl, 12 records from the data owner) replaces the
#    hand-written stopgap. --hand-written is gone with it; r04..r07 are now a learning
#    result on corpus records rather than memorisation of records we wrote ourselves.
#  * one-to-many runs the real ONETOMANY_PANEL.json AND the hand-written synthetic
#    imbalance group together. The corpus supplied no group with a repeated-label
#    imbalance of >=3 rows at this size, so that sub-gate rests on a synthetic group;
#    load_records keeps each row's engine, and the report marks every group
#    corpus or synthetic_handwritten.
#  * the M3 chain goes through inference.decode_chain at the scored shape (5 x 10 = 50),
#    not one greedy plan per record.
set -u
cd ~/edit-small-mol
export PYTHONPATH=src
PY=~/miniconda3/envs/quris/bin/python
R=/mnt/bescratch/covf_v93_runs
P=/mnt/bescratch/covf_v93_panels/overfit_v1.jsonl
O=/mnt/bescratch/covf_v93_panels/ONETOMANY_PANEL.json,/mnt/bescratch/covf_v93_panels/handwritten_onetomany_v1.jsonl
NOISE='it/s\]|it\]'

avail=$(df --output=avail -BG /mnt/bescratch | tail -1 | tr -dc '0-9')
echo "=== preflight: /mnt/bescratch ${avail}G avail ==="
if [ "$avail" -lt 20 ]; then echo "ABORT: <20G free"; exit 1; fi
test -f "$P" || { echo "ABORT: real panel $P not on this machine"; exit 1; }

# max_new_tokens per task, from MEASURED gold completion lengths on the real panels
# (see GATES.md "Generation budget"). On the 12-record gate panel the gold maxima are
# M1 52, M3-M 52, M3-R 71, M2 115 tokens. These budgets are ~3x that, because a model
# may legitimately be more verbose than gold and a completion cut mid-string parses as
# malformed -- which would fail the gate for OUR budget rather than for the model.
for T in M1:192:r11 M3-M:192:r12 M2:384:r13 M3-R:256:r14; do
  task=${T%%:*}; rest=${T#*:}; mnt=${rest%%:*}; tag=${rest#*:}
  echo "=== $tag overfit $task on the REAL panel ==="
  $PY -u -m covalentformer_model.cli overfit --records $P \
    --run-dir $R/${tag}_overfit_real_$task --tasks $task \
    --rank 32 --alpha 64 --lr 1e-4 --accum 12 --steps 60 --dropout 0.0 \
    --max-new-tokens $mnt --save-adapter 2>&1 | grep -vE "$NOISE"
done

echo "=== r15 resume gate on the real panel, control ==="
$PY -u -m covalentformer_model.cli resume --records $P --run-dir $R/r15_resume_real \
  --tasks M1 --rank 32 --alpha 64 --lr 1e-4 --accum 4 --steps 8 2>&1 | grep -vE "$NOISE"
echo "=== r15 resume gate, FRESH PROCESS resume ==="
$PY -u -m covalentformer_model.cli resume --records $P --run-dir $R/r15_resume_real \
  --tasks M1 --rank 32 --alpha 64 --lr 1e-4 --accum 4 --steps 8 \
  --resume-from $R/r15_resume_real/ck_step_004 2>&1 | grep -vE "$NOISE"
$PY -u -m covalentformer_model.cli resume-compare --run-dir $R/r15_resume_real

echo "=== r16 one-to-many: real groups + the labelled synthetic imbalance ==="
$PY -u -m covalentformer_model.cli onetomany --records "$O" --run-dir $R/r16_onetomany_real \
  --tasks M3-M --rank 32 --alpha 64 --lr 1e-4 --accum 8 --steps 30 \
  --k 8 --temperature 1.0 --top-p 0.95 --max-new-tokens 64 2>&1 | grep -vE "$NOISE"

# PREFLIGHT, minutes of GPU against a 5x10 whose plan failures are mostly our budget:
# chemdfm_base caps max_new_tokens at 192 (cut from the card's 1024 for run cost), and a
# truncated PLAN loses its closing tag, parses as malformed, and spends all ten of its
# product slots with no backfill. inference.decoding_for_method raises it per TASK --
# the planner gets 256, M2 and its M0-HSY control both get 384 -- and op_infer resolves
# that rather than decoding every arm at the profile's 192. Gold M3-R on this panel maxes
# at 71 tokens, so 256 is ample; but gold is a floor, not a ceiling, for what a model
# emits, so read the RATE before spending the full budget.
# NOTE: --max-new-tokens is deliberately NOT passed to any infer run. The budget lives on
# the MethodSpec beside its recorded reason, and a driver flag could only disagree with it.
echo "=== r16b planner truncation preflight: M3-R alone at K=5 ==="
$PY -u -m covalentformer_model.cli infer --records $P --run-dir $R/r16b_plan_preflight \
  --tasks M3-R --k 5 --rank 32 --alpha 64 --decoding chemdfm_base \
  --backbone-revision b3b1d2143bb3e307e6b6dae794f6e9b0a83a45ef \
  --adapter-path M3-R=$R/r14_overfit_real_M3-R/adapter_final 2>&1 | grep -vE "$NOISE"
# BLOCKING, not advisory. A full 5x10 whose plan failures are mostly our token budget
# would be read as a result about the planner, so the driver refuses to spend it.
V=$($PY -c "import json,sys; b=json.load(open(sys.argv[1]))['truncated_by_our_token_budget']; print('%s|%s' % (b['verdict'], b['regime'].split(':')[0]))" \
      $R/r16b_plan_preflight/infer_M3-R.json)
REGIME=${V#*|}; V=${V%%|*}
echo "--- preflight regime: $REGIME (12 records = gate panel => ANY truncation aborts) ---"
echo "--- preflight verdict: $V ---"
# OK = nothing truncated. KNOWN_TAIL = truncation at or under 1%, which is the expected
# tail of gold lengths (corpus max 527/607 tokens, far above their p99s) and NOT a reason
# to rerun. Only a RATE above the tail means the budget is shaping the result.
if [ "$V" = "RAISE_MAX_NEW_TOKENS_AND_RERUN" ]; then
  $PY -c "import json,sys; b=json.load(open(sys.argv[1]))['truncated_by_our_token_budget']; print(b.get('action',''))" \
      $R/r16b_plan_preflight/infer_M3-R.json
  echo "ABORT: not spending a 5x10 whose plan failures would mostly be our token budget."
  exit 1
fi

echo "=== r17 M3 autonomous chain at the SCORED shape 5x10 ==="
$PY -u -m covalentformer_model.cli infer --records $P --run-dir $R/r17_m3_chain_real \
  --tasks M3 --rank 32 --alpha 64 --budget-k 50 --n-plans 5 --n-products 10 \
  --decoding chemdfm_base --backbone-revision b3b1d2143bb3e307e6b6dae794f6e9b0a83a45ef \
  --adapter-path M3-R=$R/r14_overfit_real_M3-R/adapter_final \
                 M3-M=$R/r12_overfit_real_M3-M/adapter_final 2>&1 | grep -vE "$NOISE"

echo "=== ALL GATES DONE ==="
