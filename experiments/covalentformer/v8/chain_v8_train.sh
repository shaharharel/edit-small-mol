#!/usr/bin/env bash
# Train one v8 arm for a FIXED number of epochs, keeping every checkpoint, selecting nothing.
#   $1  run name            e.g. v8cap3, v8cap3_R, v8cap3_M
#   $2  corpus dir on this host, holding sft_pocket.jsonl
#   $3  epochs, default 3
#   $4  reason weight: none (M arms: the completion is the molecule) | inv_k (R and joint arms)
#   $5  eval/save cadence in OPTIMIZER steps, default 350 (~4 readings per epoch at 11k rows)
#   $6  OPTIONAL adapter to continue instead of a fresh LoRA, or "-" for none
#   $7  OPTIONAL extra flags passed straight to train_sft.py, e.g. "--lr 5e-5 --lora-r 8".
#       This is how a config variant is run without a new script: the arm's NAME records what was
#       varied and the train_config.json it writes records the value, so a sweep stays auditable.
#
# WHY THIS IS NOT chain_rm_train.sh. That chain runs `--epochs 8 --patience 10` and then picks the
# checkpoint with the lowest eval_loss. Both halves are wrong for what we are now testing:
#
#   EARLY STOPPING ENDED EVERY v6 ARM INSIDE ONE EPOCH. M stopped at epoch 1.17 and R at 0.62 with
#   its best at 0.31, because patience is counted in EVALUATIONS and a 50-step grid makes 10
#   evaluations 0.31 epochs of grace. Every v6 number is therefore a floor from a model that never
#   saw its corpus twice. `--select keep_all` removes the stop entirely and `--epochs` becomes the
#   actual budget.
#
#   EVAL LOSS ANTI-SELECTS R CHECKPOINTS. Within one arm the loss-best checkpoint scored +0.003 on
#   the same-document specificity gap and a LATER one +0.020 -- 7x better on the objective, worse
#   on the loss. So nothing here calls pick_best_checkpoint.py: the arm ships all its checkpoints
#   and they are scored by GENERATION afterwards.
#
# The v8 corpus does not need the degeneracy cap v6 needed (1.0% of rows sit in a (prompt, reason)
# group against v6's 66.9%, and one rationale spans at most 12 inputs against v6's 50), so there is
# no reason left for a run to plateau early other than the budget set here.
#
# FULL CHECKPOINTS, not model-only: --save-total-limit 0. On preemptible hardware a model-only
# checkpoint cannot resume a schedule, and at this cadence 3 epochs is ~12 checkpoints -- about
# 10 GB with optimizer state, which is affordable and is what makes `--resume auto` meaningful.
set -u
NAME=${1:?run name}
DATA=${2:?corpus dir}
EPOCHS=${3:-3}
RW=${4:-inv_k}
EVERY=${5:-350}
INIT=${6:-}
[ "$INIT" = "-" ] && INIT=""
[ -n "$INIT" ] && INIT_ARG="--init-adapter $INIT" || INIT_ARG=""
EXTRA=${7:-}
cd ~/covf_v6 || exit 1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate quris
L=~/covf_v6/chain_${NAME}.log
OUT=~/covf_v6/sft_runs/${NAME}
say(){ echo "$(date '+%m-%d %H:%M:%S') $*" >> "$L"; }
say "=== $NAME start on $DATA | ${EPOCHS}ep, reason-weight $RW, eval/save every $EVERY steps${EXTRA:+ | extra: $EXTRA} ==="
python train_sft.py --model chemdfm --arm pocket --seed 0 --max-length 2560 \
    --select keep_all --epochs "$EPOCHS" --eval-every-steps "$EVERY" --warmup-steps 100 \
    --save-total-limit 0 --reason-weight "$RW" --resume auto $INIT_ARG $EXTRA \
    --data-dir "$DATA" --out "$OUT" > "$OUT".train.log 2>&1 \
  && say "trained $EPOCHS epochs" || { say "TRAINING FAILED -- see $OUT.train.log"; exit 1; }
say "checkpoints: $(ls -d "$OUT"/checkpoint-* 2>/dev/null | wc -l) (none selected -- score by generation)"
