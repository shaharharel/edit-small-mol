#!/usr/bin/env python3
"""Draw the final validation sample: 100 retained pairs from the representative-100 cohort.

WHY THIS SCRIPT EXISTS, AND WHAT IT REFUSES TO DO

Every earlier quality round in this project sampled differently, so the numbers could not be
compared and we re-litigated the methodology instead of the result. This draws ONE sample that
all five validations score, so faithfulness, identity, leakage, consistency and their
intersection are measured on the SAME pairs and a joint usability rate is actually computable.

Three properties the earlier rounds lacked:

1. INCLUSION PROBABILITIES ARE RECORDED. Stratified sampling over-represents rare strata on
   purpose. A raw mean over the sample is therefore NOT an estimate of corpus quality. Each row
   carries `p_include` and `weight` (= 1/p_include), and the aggregator must use them. We got
   this wrong before by quoting a stratified sample's raw rate as a production rate.

2. THE ENUMERATION FLAG IS PER PAIR, NOT PER EPISODE. doc_16893 contributes 225 pairs, 12% of
   the whole corpus, and its named and enumerated pairs sit inside the SAME episodes. An
   episode-level flag would call all 225 enumerated or all 225 discussed; both are wrong.

3. NO VERDICTS, NO ANSWER KEY, AND LEAKAGE IS BUILT SEPARATELY. The faithfulness/identity file
   shows both structures. The leakage file withholds the product. A validator who has seen the
   product cannot judge whether the reasoning reveals it, so these must go to different people
   and are therefore different files.

Usage:
    python experiments/covalentformer/v9/sample_final_validation.py [--n 100] [--seed 31415]
"""
import argparse
import collections
import glob
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PRIMARY = 'data/v9_repr100/workspaces/*/out/*__a.json'
TASKS = 'data/v9_repr100/tasks'
SAMPLE = 'data/v9_repr100/SAMPLE.json'
OUT = 'data/v9_final_validation'

# A pair is "retained" if it could actually reach training: both legs named, and not a
# self-declared non-pair. We do NOT require both values -- a pair with reasoning and no
# measured delta is still a design record, and excluding them would bias the sample toward
# papers with intact tables, which is exactly the defect we are trying to measure.
def retained(pair):
    b = (pair.get('before') or pair.get('before_label') or '').strip()
    a = (pair.get('after') or pair.get('after_label') or '').strip()
    return bool(b) and bool(a) and b != a


def enumeration_class(pair, episode):
    """explicitly_discussed vs systematically_enumerated, PER PAIR.

    The signal is how the reader established the pair, not how the episode was framed.
    `explicit_reference` / a quote naming both labels => discussed. Order-assignment,
    series context or a table scope => enumerated. Anything else is unclear and is kept
    as its own class rather than forced into one of the two.
    """
    link = (pair.get('intent_pair_link') or episode.get('intent_pair_link') or '').lower()
    if pair.get('assignment_by_order') or pair.get('before_inferred'):
        return 'systematically_enumerated'
    if link in ('explicit_reference', 'explicit', 'stated_series_parent'):
        return 'explicitly_discussed'
    if link in ('series_context', 'table', 'paragraph_context'):
        return 'systematically_enumerated'
    if (pair.get('pair_source') or '').lower() == 'table':
        return 'systematically_enumerated'
    if (pair.get('pair_source') or '').lower() == 'prose':
        return 'explicitly_discussed'
    return 'unclear'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--seed', type=int, default=31415)
    ap.add_argument('--allow-incomplete', action='store_true',
                    help='draw even if fewer than 100 papers are in (records how many)')
    a = ap.parse_args()
    os.chdir(ROOT)

    files = sorted(glob.glob(PRIMARY))
    if len(files) < 100 and not a.allow_incomplete:
        sys.exit('only %d of 100 primaries present; rerun when extraction finishes, '
                 'or pass --allow-incomplete' % len(files))

    quint = {}
    S = json.load(open(SAMPLE))
    by_doi = {p['doi'].lower(): p for p in S['papers']}
    for t in glob.glob(os.path.join(TASKS, '*.json')):
        d = json.load(open(t))
        pid = os.path.basename(t)[:-5]
        row = by_doi.get((d.get('doi') or '').lower())
        if row:
            quint[pid] = row['quintile']

    pool = []
    per_paper = collections.Counter()
    for f in files:
        d = json.load(open(f))
        paper = d.get('paper') or os.path.basename(f).split('__')[0]
        # publication type: the corpus has no metadata field for it (E31). Use the reader's
        # own source_remove as the signal -- reviewer_interpretation/reported only arise in
        # secondary literature -- and mark it approximate so adjudicators can correct it.
        srs = {e.get('source_remove') for e in d.get('episodes') or []}
        ptype = 'secondary_approx' if srs & {'reviewer_interpretation', 'reported'} else 'primary_approx'
        for ei, e in enumerate(d.get('episodes') or []):
            for pi, p in enumerate(e.get('pair_changes') or []):
                if not retained(p):
                    continue
                pool.append({
                    'pair_uid': '%s/e%d/p%d' % (paper, ei, pi),
                    'paper': paper,
                    'episode_id': e.get('episode_id') or 'e%d' % ei,
                    'quintile': quint.get(paper, 0),
                    'publication_type': ptype,
                    'enumeration': enumeration_class(p, e),
                    'ambiguous': bool(e.get('ambiguous') or p.get('ambiguous')),
                })
                per_paper[paper] += 1

    if not pool:
        sys.exit('no retained pairs found -- check the retained() predicate against the schema')

    # Strata: quintile x enumeration x publication type. Allocate proportionally but with a
    # floor, so rare-but-important cells (secondary literature, unclear enumeration) are
    # represented; the floor is exactly why weights are mandatory downstream.
    cells = collections.defaultdict(list)
    for r in pool:
        cells[(r['quintile'], r['enumeration'], r['publication_type'])].append(r)

    rnd = random.Random(a.seed)
    alloc = {}
    total = len(pool)
    for k, v in cells.items():
        alloc[k] = max(1, round(a.n * len(v) / total))
    # trim/grow to exactly n, largest cells absorb the difference
    while sum(alloc.values()) > a.n:
        k = max(alloc, key=lambda k: (alloc[k], len(cells[k])))
        if alloc[k] > 1:
            alloc[k] -= 1
        else:
            break
    while sum(alloc.values()) < a.n:
        k = max(cells, key=lambda k: len(cells[k]) - alloc[k])
        alloc[k] += 1

    picked = []
    for k, v in cells.items():
        take = min(alloc[k], len(v))
        rnd.shuffle(v)
        for r in v[:take]:
            r = dict(r)
            p_inc = take / len(v)
            r['stratum'] = '|'.join(str(x) for x in k)
            r['stratum_size'] = len(v)
            r['p_include'] = round(p_inc, 6)
            r['weight'] = round(1.0 / p_inc, 6)
            picked.append(r)
    rnd.shuffle(picked)

    os.makedirs(OUT, exist_ok=True)
    meta = {
        'seed': a.seed,
        'n_requested': a.n,
        'n_drawn': len(picked),
        'papers_in_cohort': len(files),
        'retained_pairs_in_cohort': total,
        'papers_contributing': len(per_paper),
        'design': (
            'One sample scored by ALL five validations (faithfulness, identity, leakage, '
            'consistency, joint usability) so the intersection is computable on the same pairs. '
            'Stratified by compound-count quintile x per-pair enumeration class x (approximate) '
            'publication type, with a floor of 1 per non-empty cell.'),
        'weighting_is_mandatory': (
            'Each row carries p_include and weight=1/p_include. A raw mean over this sample is '
            'NOT a corpus estimate: rare strata are deliberately over-represented. Report '
            'weighted rates for production projections and raw rates only per stratum.'),
        'known_limits': [
            'publication_type is inferred from source_remove, not a metadata field (E31): '
            'approximate, and adjudicators are asked to correct it.',
            'enumeration class is derived from how the reader established the pair; the '
            '"unclear" class is kept rather than forced (D43 is unresolved by design).',
            'retained() does not require both experimental values: requiring them would bias '
            'the sample toward papers with intact tables (E33), the very defect under study.',
        ],
        'stratum_allocation': {'|'.join(str(x) for x in k): alloc[k] for k in sorted(cells)},
    }
    json.dump({'meta': meta, 'pairs': picked},
              open(os.path.join(OUT, 'VALIDATION_SAMPLE.json'), 'w'), indent=1)

    print('cohort: %d papers, %d retained pairs' % (len(files), total))
    print('drew %d pairs over %d strata, seed %d' % (len(picked), len(cells), a.seed))
    print('\nby enumeration class (sample / cohort):')
    cs = collections.Counter(r['enumeration'] for r in pool)
    ss = collections.Counter(r['enumeration'] for r in picked)
    for k in sorted(cs):
        print('   %-26s %3d / %5d  (%.0f%% of cohort)' % (k, ss[k], cs[k], 100 * cs[k] / total))
    print('\nby quintile (sample):   %s' % dict(sorted(collections.Counter(
        r['quintile'] for r in picked).items())))
    print('by publication type:    %s' % dict(collections.Counter(
        r['publication_type'] for r in picked)))
    print('papers represented:     %d' % len(set(r['paper'] for r in picked)))
    print('\nwrote %s/VALIDATION_SAMPLE.json' % OUT)


if __name__ == '__main__':
    main()
