#!/bin/bash
# M3 autonomous chain on E2Dev. K=10 DECLARED; allocation 5 plans x 2 products.
# The declared K=50 allocation was 5 x 10, so this holds n_plans at its declared value and reduces
# products per plan -- a budget reduction, not a different protocol. 2x5 would halve the planner
# condition and 10x1 would leave no within-plan variation at all, which would make the
# plan-conditioned clustering result (+0.0301, CI excluding zero) uncomputable on this panel.
#
# NO DELETION ANYWHERE. `dump` overwrites infer_M3.json in place, so clearing the run directory
# was never needed; a stale artifact from an interrupted try is replaced, not merged. Removing a
# variable-valued path is how a cleanup step becomes an incident.
set -euo pipefail
K=10; NPLANS=5; NPROD=2
P=$HOME/miniconda3/envs/quris/bin/python
SRC=/mnt/covfout/sarsmith/src/ac22396/src
SH=/mnt/covfout/e2dev_gen/shards
OUT=/mnt/covfout/e2dev_gen/M3; mkdir -p "$OUT"
REC=/mnt/covfout/sarsmith/workers/$(hostname)_M3.json
export PYTHONPATH=$SRC
atomic() { printf '%s' "$1" > "$REC.tmp" && mv -f "$REC.tmp" "$REC"; }
done_n=0; t0=$(date +%s)
for f in "$SH"/shard*.json; do
  s=$(basename "$f" .json); RD="$OUT/$s"; O="$RD/infer_M3.json"
  if $P /mnt/covfout/e2dev_panel/shard_gen_panel.py check --shard-in "$f" --shard-out "$O" --k "$K" >/dev/null 2>&1; then
    done_n=$((done_n+1)); echo "SKIP $s complete"; continue
  fi
  mkdir -p "$RD"
  atomic "{\"arm\":\"M3\",\"k\":$K,\"allocation\":\"${NPLANS}plans_x_${NPROD}products\",\"shard\":\"$s\",\"state\":\"running\",\"shards_done\":$done_n,\"elapsed_s\":$(( $(date +%s)-t0 )),\"declared\":\"K=10 declared; allocation 5 plans x 2 products; declared K=50 allocation was 5 x 10\"}"
  st=$(date +%s)
  $P -m sarsmith_model.cli infer --model /mnt/covfout/sarsmith_e1/ckpt/OpenDFM__ChemDFM-v2.0-14B \
     --tasks M3 \
     --adapter-path M3-R=/mnt/covfout/covf_v93_runs/m3r/snapshot_best_step_000054 \
                    M3-M=/mnt/covfout/covf_v93_runs/m3m/snapshot_best_step_000054 \
     --queries "$f" --method M3 --budget-k $K --n-plans $NPLANS --n-products $NPROD \
     --dtype bfloat16 --device-map cuda:0 --run-dir "$RD" >> "$OUT/$s.log" 2>&1
  en=$(date +%s); done_n=$((done_n+1)); echo "DONE $s in $((en-st))s"
done
atomic "{\"arm\":\"M3\",\"k\":$K,\"state\":\"all_shards_complete\",\"shards_done\":$done_n,\"elapsed_s\":$(( $(date +%s)-t0 ))}"
