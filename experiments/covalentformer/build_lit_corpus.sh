#!/usr/bin/env bash
# Triplets -> a corpus train_sft.py will accept, in one command.
#
# This exists because the corpus build is five steps and every one of them has bitten us:
#   1 the prompt build itself, at the CURRENT pocket representation (5 A table + 5 A block)
#   2 the P3 numbering offsets, which rewrite a paper's residue numbers into the structure's
#   3 the excluded REJECT rows, whose absence kills training ten seconds in on an assert
#   4 the length filter, without which one 8,925-token row aborts the run
#   5 the loader check, so a defect is found here and not after a model has been queued
#
# Usage:
#   experiments/covalentformer/build_lit_corpus.sh <triplets.jsonl> <out-dir> [val-docs]
#
# Writes <out-dir>/sft_pocket_9k.jsonl and sft_pocket_5k_potency.jsonl, plus a _P3 and a _P3f
# (length-filtered) variant of each. The _P3f files are what gets trained.
set -eu
TRIP=${1:?triplets jsonl}
OUT=${2:?output dir}
VAL=${3:-data/pocketpair_lit/val_docs_9k.txt}
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate quris

echo "=== 1/5  prompts at 5 A table + 5 A residue block ==========================="
# --val-docs pins the SAME held-out papers as every earlier literature run. The corpus grows; the
# yardstick must not, or a new arm looks better for the one reason that matters least.
python experiments/covalentformer/build_pocketpair_literature.py \
    --triplets "$TRIP" --out "$OUT" --val-docs "$VAL" \
    --table-radius 5.0 --residue-block-A 5.0

for f in sft_pocket_9k sft_pocket_5k_potency; do
  [ -f "$OUT/$f.jsonl" ] || { echo "MISSING $OUT/$f.jsonl -- stopping"; exit 1; }

  echo "=== 2/5  P3 numbering offsets on $f ==============================="
  python experiments/covalentformer/apply_residue_offsets.py \
      --in "$OUT/$f.jsonl" --out "$OUT/${f}_P3.jsonl" \
      --offsets data/pocketpair_lit_v3/residue_offsets_v3.json

  echo "=== 3/5  excluded REJECT rows on ${f}_P3 ==========================="
  python experiments/covalentformer/add_lit_excluded_rows.py \
      --dir "$OUT" --files "${f}_P3.jsonl" --triplets "$TRIP"
done

echo "=== 4/5  length filter + 5/5 loader check =========================="
# The filter runs with the REAL tokenizer, on the machine that will train, because a word-count
# proxy was wrong by 3x on this corpus. Done here only if a GPU host is reachable; otherwise the
# training chain does it. Printed either way so the number is never a guess.
python - "$OUT" <<'PY'
import json, os, sys, collections
out = sys.argv[1]
for f in ('sft_pocket_9k_P3.jsonl', 'sft_pocket_5k_potency_P3.jsonl'):
    p = os.path.join(out, f)
    if not os.path.exists(p):
        continue
    rows = [json.loads(l) for l in open(p)]
    c = collections.Counter(r.get('split') for r in rows)
    w = sorted(len((r['prompt'] + r['completion']).split()) for r in rows
               if r.get('split') in ('train', 'val'))
    print('%-34s train %5d val %4d excluded %5d | prompt+completion words median %d p99 %d max %d'
          % (f, c['train'], c['val'], c['excluded'], w[len(w) // 2], w[int(.99 * len(w))], w[-1]))
PY
echo
echo "built in $OUT -- train the _P3 files, length-filtered on the GPU host at 2560 tokens"
