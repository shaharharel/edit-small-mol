#!/usr/bin/env bash
# The rationale provenance ladder: ONE adapter (v6M), ONE prompt set, five sentence sources.
# Everything here is generation + scoring, no training, so the only variable is the sentence.
#
# `oracle` is NOT re-run -- gens_v6M.jsonl already is the oracle rung (14.3% own-exact / 32.8%
# set-exact), and regenerating it would spend 40 min to reproduce a number we have.
set -u
cd ~/covf_v6 || exit 1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate quris
L=~/covf_v6/ladder.log
ADAPTER=~/covf_v6/sft_runs/v6M/adapter_best
say(){ echo "$(date '+%m-%d %H:%M:%S') $*" >> $L; }
say "=== ladder start (adapter $ADAPTER) ==="
for rung in shuffled pipeline joint_self v53 none; do
  P=~/covf_v6/ladder/ladder_${rung}.jsonl
  [ -f "$P" ] || { say "$rung: prompts MISSING at $P -- skipped"; continue; }
  python gen_from_prompts.py --model chemdfm --adapter $ADAPTER \
      --prompts "$P" --out ~/covf_v6/gens_ladder_${rung}.jsonl --max-new 256 --resume >> $L 2>&1 \
    && say "$rung generated ($(wc -l < ~/covf_v6/gens_ladder_${rung}.jsonl) rows)" \
    || { say "$rung GEN FAILED"; continue; }
  python score_lit_eval.py --gens ~/covf_v6/gens_ladder_${rung}.jsonl --tag ladder_${rung} \
      --eval "$P" --out ~/covf_v6/eval_scores_common.json >> $L 2>&1 \
    && say "$rung scored" || say "$rung SCORING FAILED"
done
say "=== ladder complete ==="
touch ~/ladder.DONE
