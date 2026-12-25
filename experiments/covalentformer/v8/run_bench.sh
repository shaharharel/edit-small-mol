#!/usr/bin/env bash
# Generate on the held-out benchmark and score it, for ONE checkpoint, on the GPU host.
#
#   bash run_bench.sh <label> <adapter-dir> <arm-kinds> [num-samples] [paper-limit]
#
#   label        a name for the output dir, e.g. v8bR_ck1200
#   adapter-dir  a checkpoint directory holding adapter_model.safetensors, or "base" for no LoRA
#   arm-kinds    comma list from: joint,R,M_oracle,M_swap_pair,M_swap_doc
#   num-samples  generations per prompt (default 8). Retrieval is only comparable between runs
#                with the SAME value, so it is recorded in the output meta.
#   paper-limit  cap the benchmark to the first N papers of each tier (default 0 = all 203)
#
# WHY A PAPER LIMIT AND NOT A ROW LIMIT. Per-paper retrieval asks what fraction of a paper's
# analogue pool the model proposes, pooling every row of that paper. Dropping rows at random
# shrinks the numerator while leaving the denominator alone, so a row-limited run reports a
# retrieval figure that is low for a reason that has nothing to do with the model. Cutting whole
# PAPERS keeps every surviving paper's accounting intact.
#
# COST. ~1,000-token prompts and ~90 new tokens on a 14B: roughly 2-3 s per prompt at
# num_return_sequences=8, so 2,000 prompts is ~1.5 h per arm kind. Five arm kinds over four
# candidate models is more GPU than a night has; pick arm kinds deliberately. The useful minimum
# is `joint` for a joint model, `R` plus `M_oracle` for the split, and the two swaps ONLY for the
# M checkpoint that is actually in contention -- the swaps answer a question about one model, not
# a leaderboard.
#
# GENERATION IS RESUMABLE. gen_from_prompts.py --resume keys on the prompt, so a preempted run
# re-enters where it stopped rather than regenerating; this script always passes it.
set -u
LABEL=${1:?label}
ADAPTER=${2:?adapter dir or "base"}
KINDS=${3:?comma list of arm kinds}
NSAMP=${4:-8}
PLIMIT=${5:-0}

cd ~/covf_v6 || exit 1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate quris

BENCH=~/covf_v6/eval_bench.json
PROMPTS=/mnt/covfout/v8_bench/prompts
OUT=/mnt/covfout/v8_bench/runs/$LABEL
mkdir -p "$OUT"
LOG=$OUT/run.log
say(){ echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }

if [ ! -f "$PROMPTS/joint.jsonl" ]; then
  say "building prompt sets (once, shared by every candidate)"
  python make_bench_prompts.py --corpus-dir /mnt/covfout/v8_corpora/sft_out_v8b \
      --bench "$BENCH" --out-dir "$PROMPTS" 2>&1 | tee -a "$LOG"
fi

ADAPTER_ARG="--adapter $ADAPTER"
[ "$ADAPTER" = "base" ] && ADAPTER_ARG=""

say "=== $LABEL | adapter=$ADAPTER | kinds=$KINDS | samples=$NSAMP | paper-limit=$PLIMIT ==="
IFS=, read -ra KS <<< "$KINDS"
for K in "${KS[@]}"; do
  SRC=$PROMPTS/$K.jsonl
  [ -f "$SRC" ] || { say "SKIP $K: no $SRC"; continue; }
  USE=$SRC
  if [ "$PLIMIT" -gt 0 ]; then
    USE=$OUT/$K.prompts.jsonl
    python - "$SRC" "$USE" "$PLIMIT" <<'PY'
import json, sys, collections
src, dst, lim = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = [json.loads(l) for l in open(src) if l.strip()]
seen = collections.defaultdict(list)
for r in rows:
    seen[r['tier']].append(r)
keep = set()
for tier, rs in seen.items():
    docs = []
    for r in rs:                       # first-seen order, deterministic
        if r['doc_id'] not in docs:
            docs.append(r['doc_id'])
    keep |= set(docs[:lim])
out = [r for r in rows if r['doc_id'] in keep]
open(dst, 'w').write('\n'.join(json.dumps(r) for r in out) + '\n')
print('paper-limited %s: %d rows over %d papers' % (dst, len(out), len({r['doc_id'] for r in out})))
PY
  fi
  G=$OUT/$K.gens.jsonl
  say "generating $K -> $G"
  python gen_from_prompts.py --model chemdfm $ADAPTER_ARG \
      --prompts "$USE" --out "$G" --num-samples "$NSAMP" \
      --temperature 0.9 --top-p 0.95 --max-new 160 --resume >> "$LOG" 2>&1 \
    || { say "GENERATION FAILED for $K -- see $LOG"; continue; }
  say "scoring $K"
  python score_bench.py --gens "$G" --bench "$BENCH" --label "${LABEL}_${K}" \
      --json "$OUT/$K.scores.json" 2>&1 | tee -a "$LOG"
done
say "=== $LABEL done; scores in $OUT/*.scores.json ==="
