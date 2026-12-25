#!/usr/bin/env python
"""Do SMARTS retrieval and compound-label resolution find the same pair?

Two independent routes to the same claim, so their agreement is a real validation and not
a self-check:

  SMARTS      -- "find ChEMBL pairs on this target that look like the described edit"
  compound_key -- "ChEMBL curated the molecule the author called 12 from this very paper"

The second is as close to ground truth as this corpus has: the curator read the paper and
assigned the label. So for any intent where both routes fire, three outcomes matter.

  CONFIRMED   the resolved pair is among the SMARTS hits. Both routes agree; highest
              confidence available without a chemist.
  SMARTS_MISSED the author's own pair is NOT among the SMARTS hits, although the SMARTS
              returned something. Whatever it returned is a substitute for the pair the
              sentence was about -- which is exactly the failure a chemist review found at
              14% outright wrong and 48% partly contaminated.
  RESOLVER_ONLY SMARTS returned nothing and the labels resolved. Pure gain.

Usage:
  python scripts/extraction/lit_retrieval_agreement.py \
      --smarts data/lit_extract/intent_pairs_strict.csv \
      --resolved data/lit_extract/intent_pairs_resolved.csv
"""
import argparse
import csv
from collections import Counter, defaultdict


def load(path, akey, bkey):
    d = defaultdict(set)
    for r in csv.DictReader(open(path)):
        d[(r['doc_file'], r['intent_id'])].add((r[akey], r[bkey]))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smarts', required=True)
    ap.add_argument('--resolved', required=True)
    ap.add_argument('--show', type=int, default=8)
    a = ap.parse_args()

    S = load(a.smarts, 'mol_a_id', 'mol_b_id')
    R = load(a.resolved, 'mol_a_id', 'mol_b_id')

    verdict = Counter()
    detail = []
    for k in sorted(set(S) | set(R)):
        s, r = S.get(k, set()), R.get(k, set())
        if not r:
            verdict['smarts_only (no labels resolved)'] += 1
            continue
        if not s:
            verdict['RESOLVER_ONLY (smarts found nothing)'] += 1
            continue
        # a pair is the same pair in either direction; the resolver keeps the author's order
        s_un = s | {(b, x) for x, b in s}
        hit = r & s_un
        if hit:
            verdict['CONFIRMED (both routes)'] += 1
        else:
            verdict['SMARTS_MISSED (author pair absent)'] += 1
            detail.append((k, len(s), len(r)))

    tot = sum(verdict.values())
    print(f'{tot} intents with at least one retrieval\n')
    for k, v in verdict.most_common():
        print(f'  {v:5d}  {v/tot:5.0%}  {k}')

    both = verdict['CONFIRMED (both routes)'] + verdict['SMARTS_MISSED (author pair absent)']
    if both:
        print(f'\nOf the {both} intents where BOTH routes fired, '
              f'SMARTS found the author\'s own pair '
              f'{verdict["CONFIRMED (both routes)"]}/{both} = '
              f'{verdict["CONFIRMED (both routes)"]/both:.0%} of the time.')
        print('That fraction is the honest accuracy of pattern retrieval against the one '
              'ground truth available, and it is measured, not reviewed.')

    if detail:
        print(f'\nSMARTS_MISSED, first {a.show} (smarts hits vs resolved pairs):')
        for (doc, iid), ns, nr in detail[:a.show]:
            print(f'   {doc:24} {iid:6} smarts {ns:4d}  resolved {nr:3d}')


if __name__ == '__main__':
    main()
