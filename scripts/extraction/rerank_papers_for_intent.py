#!/usr/bin/env python
"""Re-rank the candidate papers on whether they CONTAIN DESIGN REASONING, not compound count.

WHY THE EXISTING RANKING DOES NOT WORK. `literature_intent_papers_ranked.csv` orders 41,622
papers by `est_sar_pairs`, which is derived from how many compounds a paper mentions. Measured
against actual extraction yield on the 98-paper run, that ordering has **Spearman +0.03,
p = 0.74** -- no relationship at all. Taking the top N from it is equivalent to taking a
random N.

The reason is visible in its own top rows:

    125304  est_sar_pairs 8700  "Recent advances in the development of USP7 inhibitors."
    127065  est_sar_pairs 8641  "Recent developments in antimalarial activities of ..."

Those are REVIEWS. They mention hundreds of compounds, so they score highest, and they contain
no design reasoning of their own because their authors made nothing. The metric selects
precisely against what we need.

WHAT PREDICTS YIELD, measured on 10 papers extracted under the v3 brief:

    6-15 episodes   "Structure-activity relationships of a peptide ...", "Discovery of
                    Acylsulfonohydrazide-Derived Inhibitors ...", "SAR studies of 4-acyl ...",
                    "Novel bisaryl substituted thiazoles ...", "Nanomolar-affinity ..."
    0-4 episodes    "CoMFA and CoMSIA analyses ...", "Self-organizing maps ...", "Combining
                    selectivity and affinity predictions using SVM ...", "Pharmacophore
                    guided discovery ..."

Papers that SYNTHESISE AND ASSAY compounds yield 6-15; computational, review and
virtual-screening papers yield 0-4. The separation was perfect on those ten, and it is
decidable from the title alone. `paper_kind` cannot do this job -- all ten were labelled
`primary`.

SO THIS RANKER scores the title for evidence of original medicinal chemistry and penalises
review and in-silico framing, using compound count only as a weak tie-breaker. It is a
heuristic over titles, not a classifier over full text: it will mis-sort individual papers,
and its claim is only that it beats an ordering with zero measured signal.

HONEST LIMITATION. The predictive evidence is 10 papers. The right validation is to extract
the new top-N and compare yield against the old top-N, which is exactly what the next run
will do -- so the ranking carries `rank_old` alongside `rank_new` to make that comparison
possible after the fact.

Usage:
  python scripts/extraction/rerank_papers_for_intent.py \
      --papers data/literature_intent_papers_ranked.csv \
      --exclude-top 1000 --out ~/Downloads/papers_reranked_next1k.csv --take 1000
"""
import argparse
import csv
import os
import re
import sys

# --- strong evidence the authors made and tested compounds themselves ---
SYNTH = [
    (r'\bdesign,?\s+synthes', 6), (r'\bsynthesis\b', 5), (r'\bsynthesi[sz]ed\b', 5),
    (r'structure[-\s]activity relationship', 6), (r'\bSAR\b', 5),
    (r'\bstructure[-\s]activity\b', 5),
    (r'\bdiscovery of\b', 4), (r'\boptimi[sz]ation\b', 4), (r'\blead optimi', 5),
    (r'\bnovel\b.*\b(inhibitor|agonist|antagonist|modulator|ligand)', 3),
    (r'\banalogu?es?\b', 3), (r'\bderivatives?\b', 2), (r'\bseries\b', 2),
    (r'\bbioisoster', 3), (r'\bfragment[-\s]based\b', 2),
    (r'\bhit[-\s]to[-\s]lead\b', 5), (r'\bstructure[-\s]based design\b', 3),
    (r'\bidentification of\b', 2),
]
# --- evidence the paper reasons about OTHER people's molecules, or none ---
PENALTY = [
    (r'\brecent (advances|developments|progress)\b', -12),
    (r'\ba review\b|\breview\b|\breviews\b', -10),
    (r'\bperspective\b', -8), (r'\bprogress in\b', -8), (r'\boverview\b', -8),
    (r'\bcurrent (status|state|trends)\b', -8), (r'\bupdate\b', -5),
    (r'\bQSAR\b|\bQSPR\b', -9), (r'\bCoMFA\b|\bCoMSIA\b', -10),
    (r'\b3D[-\s]QSAR\b', -10),
    (r'\bvirtual screening\b', -8), (r'\bdocking stud', -7),
    (r'\bmolecular dynamic', -6), (r'\bin silico\b', -6),
    (r'\bmachine learning\b|\bdeep learning\b|\bneural network', -8),
    (r'\bself[-\s]organi[sz]ing\b', -9), (r'\bsupport vector\b', -9),
    (r'\bpharmacophore model', -6), (r'\bhomology model', -6),
    (r'\bdatabase\b|\bdata ?set\b', -4), (r'\bprediction of\b|\bpredicting\b', -5),
    (r'\bcrystal structure of\b', -3),
    (r'\bmeta[-\s]analysis\b', -8), (r'\bpatent\b', -5),
    (r'\bcomputational (study|approach|analysis)\b', -7),
]


def score_title(t):
    t = t or ''
    s, hits = 0, []
    for pat, w in SYNTH + PENALTY:
        if re.search(pat, t, re.I):
            s += w
            hits.append(f'{"+" if w > 0 else ""}{w}:{pat.strip(chr(92)+"b")[:22]}')
    return s, hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--papers', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--exclude-top', type=int, default=1000,
                    help='drop the first N rows of the EXISTING ranking: already extracted')
    ap.add_argument('--exclude-ids', help='optional file of doc_ids to drop, one per line')
    ap.add_argument('--take', type=int, default=1000)
    ap.add_argument('--min-compounds', type=int, default=8)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.expanduser(a.papers))))
    print(f'{len(rows):,} papers in the existing ranking')
    for i, r in enumerate(rows):
        r['rank_old'] = i + 1

    drop = set()
    if a.exclude_top:
        drop |= {r['doc_id'] for r in rows[:a.exclude_top]}
    if a.exclude_ids and os.path.exists(os.path.expanduser(a.exclude_ids)):
        drop |= {l.strip() for l in open(os.path.expanduser(a.exclude_ids)) if l.strip()}
    pool = [r for r in rows if r['doc_id'] not in drop]
    print(f'  excluded {len(drop):,} already-extracted -> pool {len(pool):,}')

    kept = []
    for r in pool:
        try:
            nc = int(r.get('n_compounds') or 0)
        except ValueError:
            nc = 0
        if nc < a.min_compounds:
            continue
        s, hits = score_title(r.get('title'))
        # compound count is a weak tie-break only: it is what the broken metric used
        r['intent_score'] = s
        r['tie'] = min(nc, 300) / 300.0
        r['why'] = '; '.join(hits[:6])
        kept.append(r)
    print(f'  {len(kept):,} with >={a.min_compounds} compounds and a scored title')

    kept.sort(key=lambda r: (-r['intent_score'], -r['tie']))
    for i, r in enumerate(kept):
        r['rank_new'] = i + 1
    take = kept[:a.take]

    out = os.path.expanduser(a.out)
    flds = ['rank_new', 'rank_old', 'intent_score', 'doc_id', 'pubmed_id', 'doi',
            'journal', 'year', 'n_compounds', 'est_sar_pairs', 'title', 'why']
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=flds, extrasaction='ignore')
        w.writeheader()
        for r in take:
            w.writerow(r)
    print(f'\nwrote {out}: top {len(take):,}')

    import statistics as st
    print(f'  intent_score: median {st.median([r["intent_score"] for r in take])}, '
          f'range {take[-1]["intent_score"]}..{take[0]["intent_score"]}')
    olds = [r['rank_old'] for r in take]
    print(f'  their position in the OLD ranking: median {st.median(olds):,.0f}, '
          f'min {min(olds):,}, max {max(olds):,}')
    print(f'  how many were in the old top 2,000: '
          f'{sum(1 for o in olds if o <= 2000)}')
    print('\n  top 8 under the new ranking:')
    for r in take[:8]:
        print(f'   {r["rank_new"]:4} (old {r["rank_old"]:6}) score {r["intent_score"]:3} '
              f'n_cmpd {r["n_compounds"]:>4}  {(r["title"] or "")[:72]}')
    print('\n  bottom 3 of the selected 1,000:')
    for r in take[-3:]:
        print(f'   {r["rank_new"]:4} (old {r["rank_old"]:6}) score {r["intent_score"]:3} '
              f'{(r["title"] or "")[:72]}')
    # what the OLD top of the remaining pool would have given, for comparison
    oldtop = sorted(kept, key=lambda r: r['rank_old'])[:a.take]
    neg = sum(1 for r in oldtop if r['intent_score'] < 0)
    print(f'\n  CONTRAST: the old ranking\'s next {a.take:,} contains {neg} papers whose '
          f'title scores NEGATIVE (review/in-silico framing); the new selection contains '
          f'{sum(1 for r in take if r["intent_score"] < 0)}.')


if __name__ == '__main__':
    main()
