#!/bin/zsh
# THE v4e ARMS -- the first training on the all-eight-fixes corpus.
#
# WHY THIS EXISTS. Every arm on disk trained on v3, which carries bugs 1-8. v4e is the corpus in
# which SAME is a real third class (d=0), the union-find split is genuinely driven by a key TUPLE,
# and all three encodings agree on the sign convention. Nothing has trained on it yet, so no
# steering number quoted tonight is from a corpus whose labels I trust.
#
# EXIT STATUS IS CHECKED. run_v3_arms.sh printed "ARM <tag> done" unconditionally: no `pipefail`,
# and `run_arm` never looked at $?. Three crashed arms printed "ALL ARMS COMPLETE" on the A100
# earlier tonight for exactly this reason. Here the pipeline status is read and a failed arm is
# named FAILED, loudly, and recorded -- the run continues to the next arm rather than dying, so a
# single bad arm cannot silently drop the other nine (tick instruction 3).
set -u
setopt pipefail
PY=/opt/miniconda3/envs/quris/bin/python
ROOT=/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer
ARMS=$ROOT/data/chembl36_pairs_v4e/arms
RUNS=$ROOT/runs
SEED=20260915
FAILED=()

run_arm () {  # armdir mode tag
  local armdir=$1 mode=$2 tag=$3
  local out=$RUNS/v4e_${tag}_s$SEED
  if [ -f "$out/history.json" ] && [ "$(ls $out/*.ckpt 2>/dev/null | wc -l)" -ge 3 ]; then
    echo "=== ARM $tag  ALREADY COMPLETE, skipping ==="
    return 0
  fi
  echo ""
  echo "=== ARM $tag  (data=$(basename $armdir) mode=$mode)  started $(date '+%H:%M:%S') ==="
  # FULL OUTPUT TO A PER-ARM LOG, tail only to the console.
  # `| tail -25` alone was copied from the v3 runner and it makes a running arm UNOBSERVABLE:
  # tail emits nothing until the pipe closes, so the console shows no step counter for the whole
  # arm and the only liveness signal left is the process's CPU time. Tonight's tick instruction
  # exists precisely because "a stalled job looks identical to a slow one" -- and this script was
  # removing the timestamp evidence that distinguishes them. Now every step line lands in
  # $out.log as it is produced, and the console still gets the last 25.
  mkdir -p $(dirname $out)
  $PY -u $ROOT/train_phaseA.py \
      --data $armdir --out $out --mode $mode --epochs 3 --seed $SEED \
      < /dev/null 2>&1 | tee ${out}.log | tail -25
  local st=${pipestatus[1]}
  if [ $st -ne 0 ]; then
    echo "=== ARM $tag FAILED (exit $st) at $(date '+%H:%M:%S') -- log above is the LAST 25 LINES ==="
    FAILED+=($tag)
  else
    echo "=== ARM $tag done $(date '+%H:%M:%S') ==="
  fi
}

# DEVICE SPLIT, AND WHY IT IS DRAWN ON PARAMETER RATHER THAN ENCODING.
#   ai-gpu  (V100a)  attach_path {binary, bin, continuous} + A0_attach_path
#   ai-gpu2 (V100b)  attach_flex {binary, bin, continuous} + A0_attach_flex
#   local MPS        wclass_binary + A0_wclass            <- this file
# The BENEFIT contrast is conditioned-vs-A0 within one parameter, so each parameter's conditioned
# arms and its OWN control must land on the SAME device. #168 measured a device noise floor of
# ~0.002 on MPS; a contrast taken across two devices would carry that floor plus whatever a V100
# adds, and the effects being chased here are ~1e-4 to 1e-2. Splitting by ENCODING instead would
# have put every control on one box and every conditioned arm on another -- the confound in its
# purest form. wclass is local because it is the smallest arm (51,916 train rows) and MPS is the
# slowest device.
run_arm $ARMS/wclass_binary          geom wclass_binary
run_arm $ARMS/wclass_binary          none A0_wclass

echo ""
if [ ${#FAILED[@]} -eq 0 ]; then
  echo "ALL v4e ARMS COMPLETED $(date '+%H:%M:%S')"
else
  echo "v4e RUN FINISHED WITH ${#FAILED[@]} FAILED ARM(S): ${FAILED[*]}  $(date '+%H:%M:%S')"
fi
