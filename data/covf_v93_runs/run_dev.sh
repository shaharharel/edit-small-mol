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

# The mandated comparator, on M3-M only: it is the arm the one-to-many question is about,
# and running it on all four would double a 6 h run for three arms whose rows-per-target
# is max 3 (measured on this exact panel), where the two samplers can barely differ.
echo "=== dev comparator: M3-M under row_uniform ==="
$PY -u -m covalentformer_model.cli train --records $TRAIN \
  --run-dir $R/d1_M3-M_rowuniform --tasks M3-M \
  --arms M1 M2 M3-R M3-M --max-episodes $EPISODES \
  --rank 32 --alpha 64 --dropout 0.05 --lr 1e-4 --accum 32 --epochs 1 --steps 0 \
  --sampler row_uniform --save-every 10 2>&1 | grep -vE "$NOISE"

echo "=== ALL DEV ARMS DONE ==="
