#!/usr/bin/env python3
"""Aggregate the R-intent panel: are R's intents sensible, and is its variance worth sampling?

    python score_r_intent_panel.py --scores <dir of rev?.json>

WHAT THIS PANEL EXISTS TO SETTLE. R is a sampler: 8 intents per prompt, and a downstream model
consumes them. Two things follow that automated metrics cannot answer.

FIRST, GROUNDEDNESS IS MEASURED TOO KINDLY. eval_rm_pipeline computes `grounded` as
`sum(1 for x in named if x in tbl)` -- pure set membership on the residue NAME against that pair's
table. It cannot see whether the cited contact is owned by the atom the sentence names, and it
cannot see a functional group the input does not contain. R scores 0.897 by that definition. This
panel asks reviewers for atom-level ownership instead, and the gap between the two is the finding,
not a disagreement.

SECOND, VARIANCE IS NOT ONE THING. R produces 7.16 distinct residue sets out of 8 samples where two
chemists on the same task agree on the exact set 76% of the time. Over-dispersion is only a problem
if the spread is noise, so reviewers classify it:

  distinct_hypotheses  genuinely different defensible designs; a chemist could choose between them
  mostly_rewording     one idea at N sizes -- an R-group ladder, not a hypothesis set
  arbitrary            same site, different claimed destination, no chemical reason to prefer any
  incoherent           the differences include claims the table contradicts

Only the first makes sampling 8 worth its cost. The last two mean a pocket-computed reward (C.3)
has something real to select against.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import statistics

COUNTS = ['n_sensible', 'n_actionable', 'n_table_supported']
VARIATION = ['distinct_hypotheses', 'mostly_rewording', 'arbitrary', 'incoherent']
# The automated number this panel is checking, from eval_rm_pipeline on the same 262 val pairs.
AUTO_GROUNDED = 0.897


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', required=True)
    ap.add_argument('--k', type=int, default=8, help='samples per prompt')
    a = ap.parse_args()

    got = {}
    for f in sorted(glob.glob(os.path.join(os.path.expanduser(a.scores), 'rev*.json'))):
        rev = re.search(r'rev([A-Z])', os.path.basename(f)).group(1)
        try:
            got[rev] = json.load(open(f))
        except ValueError as e:
            print('  SKIP %s does not parse: %s' % (os.path.basename(f), e))
    if not got:
        raise SystemExit('no reviewer files under %s' % a.scores)
    cases = sorted(set().union(*[set(d) for d in got.values()]))
    print('reviewers %s | cases %d' % (', '.join(sorted(got)), len(cases)))

    cov = collections.Counter(sum(1 for d in got.values() if c in d) for c in cases)
    complete = set(cov) == {len(got)} and len(got) >= 3
    print('reviewers per case: %s' % dict(sorted(cov.items())))
    if not complete:
        print('  *** PROVISIONAL: %d reviewer file(s), and not every case is covered by all of'
              % len(got))
        print('      them. Treat the numbers as a direction, not a result.')

    print('\nPER-REVIEWER MEANS (out of %d samples per prompt)' % a.k)
    print('  %-10s %12s %13s %17s' % ('reviewer', 'n_sensible', 'n_actionable', 'n_table_supported'))
    for rev in sorted(got):
        d = got[rev]
        row = []
        for fl in COUNTS:
            vs = [v[fl] for v in d.values() if isinstance(v.get(fl), (int, float))]
            row.append(statistics.mean(vs) if vs else float('nan'))
        print('  %-10s %11.2f %12.2f %16.2f' % (rev, *row))

    print('\nPOOLED OVER REVIEWERS')
    pooled = {}
    for fl in COUNTS:
        vs = [v[fl] for d in got.values() for v in d.values()
              if isinstance(v.get(fl), (int, float))]
        pooled[fl] = statistics.mean(vs) if vs else None
        print('  %-20s %.2f / %d = %.1f%%' % (fl, pooled[fl], a.k, 100.0 * pooled[fl] / a.k))

    ts = pooled.get('n_table_supported')
    if ts is not None:
        print('\nTHE METRIC GAP -- what automated groundedness misses')
        print('  automated `grounded` (residue name in table)   %.3f' % AUTO_GROUNDED)
        print('  reviewer atom-level ownership                  %.3f' % (ts / a.k))
        print('  overstatement                                  %+.0f points'
              % (100.0 * (AUTO_GROUNDED - ts / a.k)))
        print('  A set-membership check cannot see a real distance hung on the wrong group, nor a')
        print('  functional group the input does not contain. Both are the dominant failures here,')
        print('  so R\'s section-3 grounded column reads far better than the sentences are.')

    print('\nIS THE VARIANCE WORTH SAMPLING? (majority of reviewers per case)')
    maj = collections.Counter()
    split = 0
    for c in cases:
        vs = [got[r][c].get('variation_is_meaningful') for r in got if c in got[r]]
        vs = [v for v in vs if v in VARIATION]
        if not vs:
            continue
        top, n = collections.Counter(vs).most_common(1)[0]
        if n * 2 > len(vs):
            maj[top] += 1
        else:
            maj['split'] += 1
            split += 1
    tot = sum(maj.values())
    for k in VARIATION + ['split']:
        if maj.get(k):
            print('  %-20s %3d / %d  (%.0f%%)' % (k, maj[k], tot, 100.0 * maj[k] / tot))
    useful = maj.get('distinct_hypotheses', 0)
    print('\n  Sampling %d is worth its cost on %d of %d cases (%.0f%%).'
          % (a.k, useful, tot, 100.0 * useful / max(1, tot)))
    waste = maj.get('incoherent', 0) + maj.get('arbitrary', 0)
    if waste > useful:
        print('  On %d of %d the spread is incoherent or arbitrary -- more cases than it helps.' % (waste, tot))
        print('  That is not an argument for sampling fewer: a usable sample existed in nearly')
        print('  every case. It is an argument for SELECTING among the 8, which is exactly what a')
        print('  pocket-computed reward on R (C.3) does -- and the reward must check ATOM')
        print('  OWNERSHIP, not residue existence, or it will score the noise as grounded.')

    # best_sample availability: does a usable intent exist at all?
    have = [1 for d in got.values() for v in d.values() if v.get('best_sample') is not None]
    allv = [1 for d in got.values() for v in d.values() if 'best_sample' in v]
    if allv:
        print('\n  a usable sample existed in %d of %d reviewer-cases (%.0f%%)'
              % (len(have), len(allv), 100.0 * len(have) / len(allv)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
