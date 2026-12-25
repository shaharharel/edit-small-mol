#!/bin/bash
# v9.3 matched dev run, A100-B. Four arms, ONE shared reduced panel.
#
# The panel is capped at 128 EPISODES, and an episode is kept only if all four arms can
# train on it, so the four arms run the same experiment rather than four different ones.
# ~1.5 h per arm at the measured 10.8 s/step, ~6 h sequential. A reduced panel all four
# arms share is a valid comparison; a larger panel only some arms complete is not.
#
# If the result is uninteresting at this size, that is a result. Do not rerun bigger
# until an arm wins.
set -u
cd ~/edit-small-mol
export PYTHONPATH=src
PY=~/miniconda3/envs/quris/bin/python
R=/mnt/bescratch/covf_v93_runs
TRAIN=/mnt/bescratch/covf_v93_panels/matched_core_train_v1.jsonl
EPISODES=128
NOISE='it/s\]|it\]'

avail=$(df --output=avail -BG /mnt/bescratch | tail -1 | tr -dc '0-9')
echo "=== preflight: /mnt/bescratch ${avail}G avail ==="
if [ "$avail" -lt 20 ]; then echo "ABORT: <20G free"; exit 1; fi
test -f "$TRAIN" || { echo "ABORT: $TRAIN not on this machine"; exit 1; }

for task in M1 M2 M3-R M3-M; do
  echo "=== dev arm $task, grouped sampler, $EPISODES shared episodes ==="
  $PY -u -m covalentformer_model.cli train --records $TRAIN \
    --run-dir $R/d1_${task}_grouped --tasks $task \
    --arms M1 M2 M3-R M3-M --max-episodes $EPISODES \
    --rank 32 --alpha 64 --dropout 0.05 --lr 1e-4 --accum 32 --epochs 1 --steps 0 \
    --sampler grouped --save-every 10 2>&1 | grep -vE "$NOISE"
done

# The mandated row-uniform comparator, on TWO arms, because grouped-vs-row-uniform bites
# on two different axes and "the arm where the samplers differ most" has two answers:
#
#   M3-M  -- the COMPLETION-FANOUT axis: 4.19 completions per plan, max_fanout 64,
#            but only 1-3 rows on any distinct target.
#   M3-R  -- the TARGET-REPETITION axis: 1.00 completions per plan and max_fanout 1,
#            but 128 distinct targets for 927 rows, p90 18, max 76.
#
# M1 and M2 are skipped: measured on THIS panel they are identical to M3-M on both axes
# (4.19 / 64 / max 3 rows), so they would re-measure the fanout axis a third time.
# Two comparator arms, not four. Which axis each probes is recorded in its evidence file.
for CMP in M3-M:completion_fanout M3-R:target_repetition; do
  task=${CMP%%:*}; axis=${CMP#*:}
  echo "=== dev comparator: $task under row_uniform (probing $axis) ==="
  $PY -u -m covalentformer_model.cli train --records $TRAIN \
    --run-dir $R/d1_${task}_rowuniform --tasks $task \
    --arms M1 M2 M3-R M3-M --max-episodes $EPISODES \
    --rank 32 --alpha 64 --dropout 0.05 --lr 1e-4 --accum 32 --epochs 1 --steps 0 \
    --sampler row_uniform --comparator-axis $axis --save-every 10 2>&1 | grep -vE "$NOISE"
done

echo "=== ALL DEV ARMS DONE ==="
