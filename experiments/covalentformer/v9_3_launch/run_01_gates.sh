#!/usr/bin/env bash
# v9.3 item 5, stage 1: four real-data overfit gates, checkpoint reload, one-to-many.
#
# Every stage checks the artifacts and the verdict of the stage before it. A missing,
# failed or NOT_EXAMINABLE result stops the script -- dependent work is never launched on
# an unverified predecessor.
#
# Budgets are per TASK, from measured gold completion lengths; see GATES.md. They are NOT
# passed to infer runs, where inference.decoding_for_method resolves them from the
# MethodSpec beside the recorded reason.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source experiments/covalentformer/v9_3_launch/lib_gate.sh

export PYTHONPATH=src
R=${R:-/mnt/bescratch/covf_v93_runs}
PANELS=${PANELS:-/mnt/bescratch/covf_v93_panels}
P=$PANELS/overfit_v1.jsonl
O=$PANELS/ONETOMANY_PANEL.json,$PANELS/handwritten_onetomany_v1.jsonl
ACCUM=${ACCUM:-12}            # 12 records; accum 16 would duplicate records inside a step

require_disk 20
require_gpu_free
require_file "$P" "real overfit panel (12 records)"
mkdir -p "$R"

# --- four overfit gates on REAL records -------------------------------------------
# --max-new-tokens IS honoured here, unlike in `infer`. op_overfit passes a.max_new_tokens
# straight to generate_greedy, whereas op_infer resolves the budget from the MethodSpec via
# inference.decoding_for_method and ignores the flag (measured: passing 8 still yields 192).
# The no-op is specific to ONE path, so do not delete this flag on the strength of the
# comment in run_00_arm_m0.sh -- M2 at 384 and M3-R at 256 depend on it, and a silent fall
# back to 192 would truncate products and depress exact recovery for a reason that looks
# like the model failing.
for T in M1:192 M3-M:192 M2:384 M3-R:256; do
  task=${T%%:*}; mnt=${T#*:}
  d=$R/g1_overfit_$task
  log "=== overfit $task on the real panel (accum $ACCUM, max_new_tokens $mnt) ==="
  $PY -u -m covalentformer_model.cli overfit --records "$P" --run-dir "$d" \
      --tasks "$task" --rank 32 --alpha 64 --lr 1e-4 --accum "$ACCUM" --steps 60 \
      --dropout 0.0 --max-new-tokens "$mnt" --save-adapter 2>&1 | grep -vE 'it/s\]|it\]'
  persist_resolved "$d"
  require_file "$d/overfit_gate.json" "gate verdict"
  require_file "$d/overfit_generations.json" "decoded samples"
  require_file "$d/overfit_param_change.json" "parameter change table"
  require_file "$d/adapter_final/MANIFEST.json" "saved adapter manifest"
  # PASS is None when nothing was generated; require_verdict blocks on that too.
  require_verdict "$d/overfit_gate.json" PASS
done

# --- checkpoint reload / resume against an uninterrupted control -------------------
d=$R/g2_resume
log "=== resume control ==="
$PY -u -m covalentformer_model.cli resume --records "$P" --run-dir "$d" --tasks M1 \
    --rank 32 --alpha 64 --lr 1e-4 --accum 4 --steps 8 2>&1 | grep -vE 'it/s\]|it\]'
require_file "$d/resume_control.json" "control curve"
log "=== resume, FRESH PROCESS ==="
$PY -u -m covalentformer_model.cli resume --records "$P" --run-dir "$d" --tasks M1 \
    --rank 32 --alpha 64 --lr 1e-4 --accum 4 --steps 8 \
    --resume-from "$d/ck_step_004" 2>&1 | grep -vE 'it/s\]|it\]'
$PY -u -m covalentformer_model.cli resume-compare --run-dir "$d"
require_verdict "$d/resume_comparison.json" PASS

# --- one-to-many: real groups plus the LABELLED synthetic imbalance ----------------
d=$R/g3_onetomany
log "=== one-to-many (real + labelled synthetic imbalance) ==="
$PY -u -m covalentformer_model.cli onetomany --records "$O" --run-dir "$d" --tasks M3-M \
    --rank 32 --alpha 64 --lr 1e-4 --accum 8 --steps 30 --k 8 --temperature 1.0 \
    --top-p 0.95 --max-new-tokens 192 2>&1 | grep -vE 'it/s\]|it\]'
require_file "$d/one_to_many.json" "one-to-many report"

log "=== STAGE 1 COMPLETE: all gates verified, dependent stages unblocked ==="
