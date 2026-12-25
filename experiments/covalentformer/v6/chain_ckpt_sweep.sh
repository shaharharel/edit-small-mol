#!/usr/bin/env bash
# Generate the SAME benchmark from several checkpoints of one run, to test the stopping criterion.
#
# WHY. M2-v2's val loss bottoms around step 300 of 9,024 and then flattens, which reads as "the
# model converged after a third of an epoch". But the training target is TWO things concatenated:
# a rationale and a SMILES line. The literature corpus holds 9,269 rows over only 4,619 distinct
# rationales -- 71% of rows share their sentence with another row, the worst group having 48 --
# so the prose objective has far less distinct supervision than the row count suggests and can
# saturate early. Total eval_loss is dominated by rationale tokens, so a saturating prose term
# can flatten the curve while the molecule term is still improving. Early stopping then fires on
# a metric that has stopped moving for a reason that has nothing to do with the molecules.
#
# The test is direct: take an early checkpoint, the best-by-loss checkpoint and a later one, and
# generate the same 262 prompts from each. If validity, TC-to-input and the grounding metrics keep
# improving past the loss minimum, the stopping criterion is wrong for this corpus and the fix is
# to select on a generation metric. If they degrade in step with the loss, the model really has
# converged and the fix has to be in the data or the optimiser.
#
#   nohup bash chain_ckpt_sweep.sh M2v2 "100 300 550" eval262_P3.jsonl > ~/ckpt_sweep.log 2>&1 &
set -u
RUN=${1:?run name}
STEPS=${2:?space-separated checkpoint steps}
PROMPTS=${3:-eval262_P3.jsonl}
cd ~/covf_v6 || exit 1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate quris
L=~/covf_v6/ckpt_sweep_${RUN}.log
say(){ echo "$(date '+%m-%d %H:%M:%S') $*" >> $L; }
say "=== checkpoint sweep for $RUN on $PROMPTS: steps $STEPS ==="
for s in $STEPS; do
  CK=~/covf_v6/m2v2_ckpts/checkpoint-$s
  [ -d "$CK" ] || { say "step $s: no checkpoint dir, skipped"; continue; }
  OUT=~/covf_v6/gens_${RUN}_ck${s}.jsonl
  python gen_from_prompts.py --model chemdfm --adapter $CK --prompts $PROMPTS \
      --out $OUT --max-new 256 --resume >> $L 2>&1 \
    && say "step $s done ($(wc -l < $OUT) rows)" || say "step $s FAILED"
done
say "=== sweep done ==="
touch ~/CKPT_SWEEP.DONE
