#!/usr/bin/env bash
# Train one literature model to convergence, then score it the way every other arm is scored.
#   $1  run name            e.g. M1_sp_all
#   $2  corpus dir on this host, holding sft_pocket.jsonl already length-filtered
#   $3  patience in EVALUATIONS, default 10 (was 20 for M1/M2)
#   $4  OPTIONAL adapter to continue instead of a fresh LoRA. This is how M4 is built: M3's best
#       checkpoint, fine-tuned on M2's corpus. Leave empty for a from-scratch arm.
#
# SETTINGS, each one earned from the six-arm grid rather than chosen:
#   --reason-weight inv_k   one extracted episode is attached to ~7.7 analogues, so the rationale
#                           was weighted 7.7x against each molecule. This moved the peak from step
#                           125 to beyond 775 and -3.8% on the rationale segment; lowering the LR,
#                           cutting LoRA rank, fixing warmup and deleting duplicate rows were all
#                           tested and are all minor next to it.
#   --eval-every-steps 50   every literature run before the grid reported its best checkpoint at
#                           its FIRST evaluation, which is a censored minimum, not a measurement.
#   --warmup-steps 60       warmup_ratio is 3% of the CONFIGURED schedule, so lit9k's best
#                           checkpoint was step 201 of a 242-step warmup. That corpus had never
#                           been trained at a settled learning rate.
#   --epochs 8 --patience 10  run to CONVERGENCE. inv_k had not turned by step 775 of 806, so an
#                           epoch count picked in advance would again report a deadline as a floor.
#                           Patience came DOWN from 20 after M1 and M2: at 50-step evals, 20 means
#                           waiting 8,000 training samples past the best checkpoint, and both runs
#                           peaked inside one epoch and then spent an hour proving it. 10 is still
#                           4,000 samples of grace.
#   --save-total-limit      model-only saves: 140 MB a checkpoint against 800 MB with optimizer
#                           state, and a 50-step grid writes a lot of checkpoints. It must exceed
#                           the PATIENCE: at early stopping the best checkpoint is `patience`
#                           evaluations back, and keeping 4 keeps only the last 4, so the one the
#                           run was selected on gets deleted. Set to patience+4.
set -u
NAME=${1:?run name}
DATA=${2:?corpus dir}
PATIENCE=${3:-10}
INIT=${4:-}
[ -n "$INIT" ] && INIT_ARG="--init-adapter $INIT" || INIT_ARG=""
cd ~/covf_v6 || exit 1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate quris
L=~/covf_v6/chain_${NAME}.log
OUT=~/covf_v6/sft_runs/${NAME}
say(){ echo "$(date '+%m-%d %H:%M:%S') $*" >> $L; }
say "=== $NAME start on $DATA (patience $PATIENCE) ==="
python train_sft.py --model chemdfm --arm pocket --seed 0 --max-length 2560 \
    --epochs 8 --eval-every-steps 50 --warmup-steps 60 --patience $PATIENCE \
    --save-total-limit $((PATIENCE + 4)) --reason-weight inv_k --resume auto $INIT_ARG \
    --data-dir "$DATA" --out $OUT > $OUT.train.log 2>&1 \
  && say "trained" || { say "TRAINING FAILED -- see $OUT.train.log"; exit 1; }

# THE BEST CHECKPOINT, NOT THE LAST. --save-total-limit makes train_sft.py set
# load_best_model_at_end=False (reloading a checkpoint the retention policy may have deleted is a
# crash), so $OUT/adapter holds the state at EARLY STOPPING -- patience evaluations past the best,
# which at patience 10 is 4,000 samples of overfitting. M1 and M2 were scored on their best
# checkpoints only because it was pinned by hand afterwards. Nothing in this chain did it.
BEST=$(python pick_best_checkpoint.py --run $OUT) || { say "NO BEST CHECKPOINT -- not scoring"; exit 1; }
rm -rf $OUT/adapter_best && cp -r "$BEST" $OUT/adapter_best
for f in adapter_config.json tokenizer.json tokenizer_config.json special_tokens_map.json; do
  [ -f $OUT/adapter/$f ] && [ ! -f $OUT/adapter_best/$f ] && cp $OUT/adapter/$f $OUT/adapter_best/
done
say "scoring $BEST (pinned to adapter_best), NOT the last checkpoint"

run(){
  python gen_from_prompts.py --model chemdfm --adapter $OUT/adapter_best \
      --prompts $2 --out ~/covf_v6/gens_${1}.jsonl --max-new 256 --resume >> $L 2>&1 \
    && say "$1 generated" || { say "$1 GEN FAILED"; return; }
  python score_lit_eval.py --gens ~/covf_v6/gens_${1}.jsonl --tag $1 --eval $2 \
      --out ~/covf_v6/eval_scores_common.json >> $L 2>&1 && say "$1 scored" || say "$1 SCORING FAILED"
  python score_block_uptake.py --gens ~/covf_v6/gens_${1}.jsonl --eval lit_common_eval_P2.jsonl \
      --tag $1 --out ~/covf_v6/block_uptake.json >> $L 2>&1 && say "$1 uptake measured"
}
run ${NAME}      lit_common_eval_P2.jsonl
run ${NAME}_swap lit_common_eval_swap_P2.jsonl

# THE OTHER TWO BENCHMARKS, GENERATED HERE AND SCORED OFF-HOST. score_lit_eval.py reads the
# 202-prompt literature eval; the 262-pair crystal benchmark and the held-out test papers are
# different corpora and are scored with big_table.py, which takes the bench as an argument. Only
# the generation needs the GPU, so it happens while the machine is up rather than after it is
# stopped. Guarded on the file so an arm whose host lacks them still finishes its own chain.
gen_only(){
  [ -f $2 ] || { say "$2 absent -- skipping $1"; return; }
  python gen_from_prompts.py --model chemdfm --adapter $OUT/adapter_best \
      --prompts $2 --out ~/covf_v6/gens_${1}.jsonl --max-new 256 --resume >> $L 2>&1 \
    && say "$1 generated ($(wc -l < ~/covf_v6/gens_${1}.jsonl) rows)" || say "$1 GEN FAILED"
}
gen_only ${NAME}_on262 eval262.jsonl
gen_only ${NAME}_testM2 testset_M2.jsonl
say "=== $NAME done ==="
touch ~/${NAME}.DONE
