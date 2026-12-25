#!/usr/bin/env bash
# Version B, end to end and unattended: wait for the two PDB metadata passes, build the candidate
# paper list, acquire every full text we can get free, convert what arrives as PDF, and assemble
# the worker package.
#
# Every stage is resumable and skips what is already on disk, so this can be re-run after an
# interruption without losing work. Stages are sequential on purpose: EuropePMC is the backbone and
# the open-access chase is only worth starting once it is exhausted.
#
# Usage:  bash scripts/extraction/run_v2_pipeline.sh
# Log:    $LOG (tail it to see where things are)
set -u
cd "$(dirname "$0")/../.."
ROOT="$PWD"
export ROOT
P="$ROOT/data/source_papers"
V2="$ROOT/data/source_papers_v2"
LOG="${V2}/pipeline.log"
RUN="conda run -n quris --no-capture-output python"
mkdir -p "$V2"

say() { printf '\n=== %s | %s\n' "$(date '+%H:%M:%S')" "$*" | tee -a "$LOG"; }

wait_for() {  # wait_for <pgrep-pattern> <label>
  if pgrep -f "$1" >/dev/null; then
    say "waiting for $2 to finish"
    while pgrep -f "$1" >/dev/null; do sleep 30; done
  fi
  say "$2 complete"
}

say "VERSION B PIPELINE START"

# ---- stage 1: the two PDB metadata passes already running -------------------------------
wait_for "harvest_entry_pmids" "PMID harvest"
wait_for "python scripts/extraction/build_v2" "full metadata sweep"

# ---- stage 2: the candidate paper list --------------------------------------------------
# Prefer the rich table (it carries distinct-ligand counts, which rank the candidates). Fall back
# to the PMID harvest if the sweep did not produce one.
say "building candidate list"
if [ -f "$P/v2_candidate_papers.json" ]; then
  CAND="$P/v2_candidate_papers.json"
  say "using ranked candidate table: $CAND"
else
  CAND="$P/v2_entry_pmids_papers.txt"
  say "sweep produced no table; using harvested pmid list: $CAND"
fi
$RUN - <<'PYEOF' 2>&1 | tee -a "$LOG"
import json, os, collections
P = os.path.join(os.environ.get('ROOT', '.'), 'data', 'source_papers')
out = os.path.join(P, 'v2_pmids_all.txt')
rich = os.path.join(P, 'v2_candidate_papers.json')
# Prefer the ligand-filtered table. The PMID harvest only knows how many ENTRIES a paper
# deposited, and a paper with five structures of one compound -- or whose only ligands are
# glycerol and a sulfate -- cannot contain an analogue pair. Using the harvest list meant
# queueing ~8,100 papers that the ligand filter had already excluded.
if os.path.exists(rich):
    rows = [r for r in json.load(open(rich))
            if r.get('pmid') and not r.get('already_mined')]
    rows.sort(key=lambda r: -(r.get('n_ligands') or 0))
    pmids = [str(r['pmid']) for r in rows]
    src = 'ligand-filtered candidate table'
else:
    store = json.load(open(os.path.join(P, 'v2_entry_pmids.json')))
    papers = collections.defaultdict(list)
    for pdb, v in store.items():
        if v.get('pmid'):
            papers[v['pmid']].append(pdb)
    mined = set(json.load(open(os.path.join(P, 'expected_pairs.json'))))
    pmids = sorted((p for p in papers if p not in mined and len(papers[p]) >= 2),
                   key=lambda p: -len(papers[p]))
    src = 'pmid harvest (fallback: no ligand table)'
pmids = list(dict.fromkeys(pmids))
open(out, 'w').write('\n'.join(pmids) + '\n')
print('candidate papers from the %s: %d -> %s' % (src, len(pmids), out))
PYEOF

# ---- stage 3: EuropePMC full text, the backbone -----------------------------------------
say "acquiring EuropePMC full text for all candidates"
$RUN scripts/extraction/fetch_papers_by_pmid.py \
     --pmids "$P/v2_pmids_all.txt" --outdir "$V2" 2>&1 | tee -a "$LOG"
say "EuropePMC tier done: $(ls "$V2/fulltext" 2>/dev/null | wc -l | tr -d ' ') xml files"

# ---- stage 4: the free open-access routes for whatever is left ---------------------------
# Measured yield in version A was ~8% of the remainder for a lot of waiting, so it runs last and
# its failure does not block the package.
if [ -f "$V2/needs_oa_route.json" ]; then
  say "chasing open-access copies for the remainder"
  $RUN scripts/extraction/find_more_oa_copies.py \
       --missing "$V2/needs_oa_route.json" \
       --skip-unpaywall-done "$V2/unpaywall.json" \
       --out "$V2/extra_oa.json" 2>&1 | tee -a "$LOG" || say "OA index pass failed, continuing"
  $RUN scripts/extraction/fetch_oa_pdfs.py \
       --unpaywall "$V2/extra_oa.json" --pdfdir "$V2/oa_pdf" --txtdir "$V2/oa_text" \
       2>&1 | tee -a "$LOG" || say "OA pdf pass failed, continuing"
  $RUN scripts/extraction/pdf_to_structured_text.py \
       --pdfdir "$V2/oa_pdf" --txtdir "$V2/oa_text" 2>&1 | tee -a "$LOG" \
       || say "pdf conversion failed, continuing"
fi

# ---- stage 5: the worker package ---------------------------------------------------------
say "assembling the worker package"
$RUN scripts/extraction/build_handout_v2.py \
     --v2 "$V2" \
     --out "$HOME/Downloads/covalentformer_labelling_task/sar_rationale_v2" 2>&1 | tee -a "$LOG"

say "VERSION B PIPELINE END"
printf 'full texts: %s\nconverted pdfs: %s\n' \
  "$(ls "$V2/fulltext" 2>/dev/null | wc -l | tr -d ' ')" \
  "$(ls "$V2/oa_text" 2>/dev/null | wc -l | tr -d ' ')" | tee -a "$LOG"
