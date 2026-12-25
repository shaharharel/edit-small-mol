#!/bin/bash
# Large-scale generation: many samples per prompt, so the exact-match rate stops being a single
# number and becomes a COVERAGE CURVE.
#
# WHY SAMPLES AND NOT MORE PROMPTS. At 8 samples a 0.3% exact rate is 6 hits -- indistinguishable
# from the random null, and we cannot tell "the model cannot do this" from "the model does it
# rarely". Holding the 2,000 rows fixed and raising the budget to 64 answers that directly: if
# best-of-64 is still at the null, the model genuinely cannot produce the analogue; if it climbs,
# the capability is there and the problem is ranking, which is a different and fixable problem.
# More prompts would shrink error bars on a number we already know; more samples tells us something
# we do not.
#
# WHY CHUNKS. 64 samples in one call OOM'd the 40 GB card. gen_from_prompts seeds per ROW
# (seed + row_index) and --resume skips prompts already present, so re-running into the same file
# would skip everything. Each chunk therefore writes its own file with a seed offset far larger
# than the row count, guaranteeing disjoint seeds, and the chunks are concatenated at the end.
#
# Usage: bigrun.sh <label> <adapter> <prompts> <chunks> [samples_per_chunk]
set -u
LABEL=$1; ADAPTER=$2; PROMPTS=$3; CHUNKS=${4:-8}; NS=${5:-8}
source ~/miniconda3/etc/profile.d/conda.sh; conda activate quris
cd ~/covf_v6 || exit 1
OUT=/mnt/covfout/v8_bench/big/$LABEL; mkdir -p "$OUT"
LOG=/mnt/covfout/v8_bench/big_$LABEL.log

# Wait for any bench job already on this machine, so the big run never competes for the GPU.
while pgrep -f 'gen_from_prompt[s]' >/dev/null 2>&1; do
  echo "$(date '+%H:%M:%S') waiting for the running bench job to finish" >> "$LOG"; sleep 120
done

echo "$(date '+%H:%M:%S') === $LABEL: $CHUNKS chunks x $NS samples on $(wc -l < "$PROMPTS") prompts ===" >> "$LOG"
for k in $(seq 1 "$CHUNKS"); do
  F="$OUT/chunk_$k.jsonl"
  echo "$(date '+%H:%M:%S') chunk $k/$CHUNKS -> $F" >> "$LOG"
  python gen_from_prompts.py --model chemdfm --adapter "$ADAPTER" --prompts "$PROMPTS" \
    --out "$F" --num-samples "$NS" --temperature 0.9 --top-p 0.95 --max-new 160 \
    --seed $((k * 1000000)) --resume >> "$LOG" 2>&1 \
    || { echo "$(date '+%H:%M:%S') chunk $k FAILED" >> "$LOG"; exit 1; }
  echo "$(date '+%H:%M:%S') chunk $k done: $(wc -l < "$F") rows (cumulative $(cat "$OUT"/chunk_*.jsonl | wc -l))" >> "$LOG"
done
# A preemption can truncate a chunk mid-line; --resume then appends after the fragment, leaving one
# unparseable line that would kill scoring after the whole run. Drop those at merge time instead.
cat "$OUT"/chunk_*.jsonl > "$OUT/all.raw.jsonl"
python repair_jsonl.py --path "$OUT/all.raw.jsonl" --out "$OUT/all.gens.jsonl" --expect $((CHUNKS * NS)) >> "$LOG" 2>&1
echo "$(date '+%H:%M:%S') merged -> $OUT/all.gens.jsonl ($(wc -l < "$OUT/all.gens.jsonl") generations)" >> "$LOG"
rm -f ~/covf_v6/BENCH_SENTINEL
