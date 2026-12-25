#!/usr/bin/env bash
# Boltz-2 cofold of the 144 section-7 ZAP70 analogues + mol1, on the A100.
#
# WHY A LOOP AND NOT ONE `boltz predict`. This box is preemptible and the last batch here took a
# SIGTERM at 47/280 after 39 minutes, losing nothing already written but needing a human to notice.
# Each pass stages only the YAMLs with no structure on disk yet and runs those; a preemption costs
# one structure, and the next pass picks up where it stopped. The loop exits when the staging set
# is empty, so it is also the completion test.
#
# Unconstrained cofold, one diffusion sample, cached ZAP70 MSA (no --use_msa_server: the msa path
# is already in every YAML, and letting it hit the server would silently change the alignment the
# 280-anchor batch was run against).
set -u
IN=~/sec7_zap70_144
OUT=~/sec7_out
STAGE=~/sec7_stage
BOLTZ=~/miniconda3/envs/quris/bin/boltz
LOG=~/sec7_cofold.log

mkdir -p "$OUT"
for pass in $(seq 1 40); do
  rm -rf "$STAGE"; mkdir -p "$STAGE"
  n=0
  for y in "$IN"/*.yaml; do
    b=$(basename "$y" .yaml)
    # boltz writes boltz_results_<stem>/predictions/<stem>/<stem>_model_{0..N-1}.cif. The test is
    # the LAST sample, not the first: an earlier pass of this batch ran at --diffusion_samples 1,
    # and testing model_0 would mark those complete and leave them with no spread estimate.
    if ! compgen -G "$OUT/boltz_results_*/predictions/$b/${b}_model_4.cif" >/dev/null 2>&1; then
      cp "$y" "$STAGE/"; n=$((n+1))
    fi
  done
  echo "[$(date -u +%H:%M:%S)] pass $pass: $n structures still to do" | tee -a "$LOG"
  [ "$n" -eq 0 ] && { echo "ALL_DONE" | tee -a "$LOG"; touch ~/sec7_cofold.done; exit 0; }

  "$BOLTZ" predict "$STAGE" \
      --out_dir "$OUT" \
      --output_format mmcif \
      --diffusion_samples 5 \
      --no_kernels \
      >> "$LOG" 2>&1
  echo "[$(date -u +%H:%M:%S)] pass $pass exited $?" | tee -a "$LOG"
done
echo "GAVE_UP_AFTER_40_PASSES" | tee -a "$LOG"
touch ~/sec7_cofold.done
