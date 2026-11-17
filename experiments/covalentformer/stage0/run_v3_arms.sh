#!/bin/zsh
# Stage 3 of the plan: the v3 steering arms, run back-to-back on one MPS device.
#
# CHAINED ON A PID, NOT A NAME. `pgrep -f train_phaseA` matches THIS SCRIPT'S OWN argv as well as
# the job it is waiting for, so a name-based wait either returns instantly or never. The first arm
# is launched by hand and its PID passed in as $1; every later arm is a child of this script.
#
# ARM LIST AND WHY. attach_path is the only param that is clean at scale (0.00% tie-sensitivity,
# 0.00% leak at three exact levels). attach_flex is included as the contrast that SHOULD be weaker
# -- it was retired for 41.79-48.55% tie-instability, so if it scores like attach_path that is
# evidence the number is not measuring the param. wclass is included with its definitional caveat
# recorded: ~46% of its SMARTS matches are ordinary nitriles and formate esters, not warheads.
# elec_path (1320 train) and elec_flex (546) are DELIBERATELY EXCLUDED -- at those row counts the
# arm cannot separate a 1e-4 effect from noise, and running them would produce numbers that look
# like results. That exclusion is stated here rather than left as a silent gap in the output.
#
# THE mode=none CONTROL IS NOT OPTIONAL. GAP_neg vs GAP_perm (same model) measures DIRECTIONALITY;
# the A0 control measures whether conditioning BUYS anything at all. Both are needed and they are
# different quantities -- conflating them is #81/#106.
set -u
PY=/opt/miniconda3/envs/quris/bin/python
ROOT=/Users/shaharharel/Documents/github/edit-small-mol
CSV=$ROOT/experiments/covalentformer/data/chembl36_pairs_v3/phaseA_csv
RUNS=$ROOT/experiments/covalentformer/runs
SEED=20260915

if [ $# -ge 1 ] && [ -n "$1" ]; then
  echo "waiting on PID $1 (the already-running attach_path arm)..."
  while ps -p "$1" > /dev/null 2>&1; do sleep 20; done
  echo "PID $1 finished at $(date '+%H:%M:%S')"
fi

run_arm () {  # param mode tag
  local param=$1 mode=$2 tag=$3
  local out=$RUNS/v3_${tag}_s$SEED
  echo ""
  echo "=== ARM $tag  (param=$param mode=$mode)  started $(date '+%H:%M:%S') ==="
  $PY $ROOT/experiments/covalentformer/train_phaseA.py \
      --data $CSV/$param --out $out --mode $mode --epochs 3 --seed $SEED \
      < /dev/null 2>&1 | tail -20
  echo "=== ARM $tag done $(date '+%H:%M:%S') ==="
}

run_arm attach_path none A0_attach_path      # the control: no conditioning at all
run_arm wclass      geom wclass
run_arm attach_flex geom attach_flex

echo ""
echo "ALL v3 ARMS DONE $(date '+%H:%M:%S')"
echo "NOT RUN, and not an oversight: elec_path (1320 train rows) and elec_flex (546) are too small"
echo "to resolve an effect of the size attach_path is showing (~1e-4). Reporting them would be"
echo "reporting noise."
