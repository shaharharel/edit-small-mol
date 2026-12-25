#!/usr/bin/env bash
# Run incremental-CLM (Hoermann/Merk, Nat Commun 2026) on every literature paper large enough to
# be a fair test of it, then score the samples against the analogues the authors actually made.
#
# Their pipeline per paper: split the series into 4 potency boxes + a holdout of the most potent,
# fine-tune the pretrained CLM box by box, sample, evaluate. We supply the series and THEIR OWN
# splitter picks the holdout, so the held-out set is chosen by their rules and not by ours.
#
# ~20 min per paper on CPU. Papers run sequentially so a failure is attributable to one paper
# rather than to contention, and the driver never stops on one bad series -- a single unparseable
# SMILES in one paper must not cost the other 22.
#
# NOTE ON bash: macOS ships bash 3.2, which has no `mapfile`. The first version of this driver used
# it and exited instantly, silently, with status 0. The work list goes through a file instead.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../../data/baselines/ift_ws" || exit 1
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate ift
L="$HERE/../../data/baselines/ift_run.log"
IDS=/tmp/ift_ids.tsv
say(){ echo "$(date '+%m-%d %H:%M:%S') $*" >> "$L"; }

python "$HERE/_ift_worklist.py" > "$IDS" || { say "WORKLIST FAILED"; exit 1; }
NTOT=$(wc -l < "$IDS" | tr -d ' ')
say "=== incremental-CLM on $NTOT papers (>=20 compounds) ==="
OK=0
FAIL=0
while IFS= read -r LINE; do
  [ -z "$LINE" ] && continue
  DOC=$(printf '%s' "$LINE" | cut -f1)
  IDENT=$(printf '%s' "$LINE" | cut -f2)
  N=$(printf '%s' "$LINE" | cut -f3)
  TAG="doc$DOC"
  if find runs -name sampled.json -path "*$TAG*" 2>/dev/null | grep -q .; then
    say "$TAG already sampled, skipping"
    OK=$((OK+1))
    continue
  fi
  say "--- $TAG ($N compounds) setup"
  if ! ift setup "$TAG" sar/prepared.csv "$IDENT" 0 values 4 2 >> "$L" 2>&1; then
    say "$TAG SETUP FAILED"
    FAIL=$((FAIL+1))
    continue
  fi
  say "--- $TAG train+sample+eval"
  if ift run all "$TAG" pparg_2l_rnd.h5 >> "$L" 2>&1; then
    say "$TAG DONE"
    OK=$((OK+1))
  else
    say "$TAG RUN FAILED"
    FAIL=$((FAIL+1))
  fi
done < "$IDS"
say "=== incremental-CLM complete: $OK ok, $FAIL failed ==="
