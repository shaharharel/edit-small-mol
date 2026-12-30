#!/bin/bash
# CPU-only adapter. Run from repository root with the quris interpreter.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
D=experiments/sarsmith_takeover/evaluation
export PYTHONPATH="src:experiments/covalentformer/v9_3_1:$D"
py=${PYTHON:-/opt/miniconda3/envs/quris/bin/python}
run_stage() { "$py" -B "$D/$1.py"; }
run_stage prepare12k
run_stage register
# Rebuild original policies and diagnostics only if requested. No model calls.
if [[ ${1:-} == --refresh-historical ]]; then
  run_stage population
  run_stage all_scores
fi
run_stage symmetry
run_stage retrospective
run_stage chem_extend
run_stage reason_extend
run_stage compare_suite
run_stage controls
run_stage text_metrics
run_stage edits
run_stage transformation
run_stage policy_audit
run_stage publish
