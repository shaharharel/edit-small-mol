#!/usr/bin/env python
"""Nested 25/50/100% M5-H pools, NESTED BY UNIQUE HYPOTHESIS rather than by row.

WHY THE NESTING UNIT IS THE HYPOTHESIS AND NOT THE ROW. M5-H's target is the hypothesis, so a
25% pool built by sampling ROWS would carry an uncontrolled number of distinct hypotheses -- the
quantity the scaling curve is plotted against. Nesting at the hypothesis level makes each pool a
superset of the smaller one IN THE UNIT BEING VARIED, so the comparison is not confounded by the
very axis it measures. The x-axis is unique hypotheses, never rows.

EVERY ROW CARRYING A SELECTED HYPOTHESIS IS KEPT. Dropping rows within a selected hypothesis
would vary repetition at the same time as coverage, which is a second factor.

THE HISTORICAL GATE RUNS ON EVERY POOL. A pool is a NEW POPULATION and gets the same clearance as
any other -- twice in this campaign a verified-clean property turned out to be a side effect of
something being removed, so the audit runs per build rather than once.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--panel', required=True)
    ap.add_argument('--fracs', nargs='+', type=float, default=[0.25, 0.50, 1.00])
    ap.add_argument('--seed', type=int, required=True,
                    help='REQUIRED, no default -- a defaulted seed is indistinguishable from a '
                         'chosen one in the artifact.')
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--historical-assignment',
                    default='data/covf_v93_panels_historical/SPLIT_ASSIGNMENT.json')
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.panel)]
    hyp_of = {}
    for r in rows:
        h = (r.get('hypothesis') or '').strip()
        if h:
            hyp_of.setdefault(h, []).append(r)
    allh = sorted(hyp_of)
    if not allh:
        raise SystemExit('REFUSING: no non-empty hypotheses in %s' % a.panel)
    rnd = random.Random(a.seed)
    order = list(allh)
    rnd.shuffle(order)                      # one shuffle -> prefixes are nested BY CONSTRUCTION

    from sarsmith_eval.splits.historical_assignment import load_historical, audit
    hist = load_historical(a.historical_assignment)

    os.makedirs(a.outdir, exist_ok=True)
    print('M5-H NESTED POOLS -- nested by unique HYPOTHESIS, x-axis is hypotheses not rows')
    print('  source %s: %d rows, %d unique hypotheses' % (a.panel, len(rows), len(allh)))
    print()
    prev = None
    for f in sorted(a.fracs):
        k = max(1, int(round(f * len(allh))))
        sel_h = set(order[:k])              # a PREFIX of one shuffle: nesting is structural
        sel = [r for h in sel_h for r in hyp_of[h]]
        out = os.path.join(a.outdir, 'm5h_pool_%03d__HISTORICAL_SAFE.jsonl' % round(f * 100))
        with open(out, 'w') as fh:
            for r in sorted(sel, key=lambda x: str(x.get('pair_uid'))):
                fh.write(json.dumps(r, sort_keys=True) + '\n')
        sha = hashlib.sha256(open(out, 'rb').read()).hexdigest()
        pubs = sorted({str(r.get('paper_id')) for r in sel})
        rep = audit(pubs, hist)
        p = rep['publications']
        nested = 'n/a (smallest)' if prev is None else ('YES' if prev <= sel_h else 'NO')
        print('  %3d%%  hypotheses %4d  rows %6d  pubs %4d  sha %s' % (
            round(f * 100), k, len(sel), len(pubs), sha[:16]))
        print('        nested in previous: %s | namespace_matched %s/%s | test %d val %d '
              'absent %d reserved %d -> %s'
              % (nested, rep['namespace_matched'], len(pubs), p.get('test', 0),
                 p.get('validation', 0), p.get('absent', 0), p.get('forced_reserved', 0),
                 'CLEARED' if rep['clean'] else 'NOT CLEARED'))
        if not rep['clean']:
            raise SystemExit('REFUSING: pool %d%% is not publication-safe -- a pool is a NEW '
                             'population and gets the same clearance as any other.' % round(f*100))
        prev = sel_h
    return 0


if __name__ == '__main__':
    sys.exit(main())
