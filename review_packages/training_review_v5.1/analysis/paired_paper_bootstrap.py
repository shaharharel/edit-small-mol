#!/usr/bin/env python3
"""Paired publication-level clustered bootstrap over monitor re-score per-paper values.

WHY A PAIRED TEST AND WHY CLUSTERED. The monitor is 240 rows over 24 publications, and rows
from one publication are not independent. The arms are evaluated on the IDENTICAL panel, so
the per-publication difference is a matched quantity and the paired form removes between-
publication variance -- which this project has already seen dominate: marginal medians once
ranked two arms in the opposite order to their paired difference of exactly 0.0000.

WHAT IT MAY NOT BE USED FOR. Max-to-min trajectory wobble is NOT an uncertainty estimate: it
mixes the systematic post-minimum rise with measurement noise. Nothing here reads a
trajectory. The resample unit is the PUBLICATION, never the row.

Leave-one-publication-out is reported beside the interval, because with 24 clusters a single
publication can carry an interval across zero, and an interval whose sign depends on one
cluster is not evidence.

This is EXACT ARITHMETIC over values that already exist, not a re-measurement.
"""
import argparse, json, sys


def load(path):
    d = json.load(open(path))
    recs = d.get('checkpoints') or d.get('records') or []
    out = {}
    for r in recs:
        name = (r.get('checkpoint') or r.get('ckpt') or '').rstrip('/').split('/')[-1] or 'frozen'
        fpv = r.get('field_paper_values') or {}
        if fpv:
            out[name] = {f: dict(v) for f, v in fpv.items()}
    return out, d


def boot(diffs, n=100000, seed=20261222):
    import random
    rng = random.Random(seed)
    keys = sorted(diffs)
    vals = [diffs[k] for k in keys]
    n_k = len(vals)
    means = []
    for _ in range(n):
        s = 0.0
        for _ in range(n_k):
            s += vals[rng.randrange(n_k)]
        means.append(s / n_k)
    means.sort()
    lo = means[int(0.025 * n)]
    hi = means[int(0.975 * n) - 1]
    return sum(vals) / n_k, lo, hi


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True, help='arm A re-score json')
    ap.add_argument('--b', required=True, help='arm B re-score json')
    ap.add_argument('--label-a', default='A'); ap.add_argument('--label-b', default='B')
    ap.add_argument('--checkpoint', default='snapshot_best_step_000052')
    ap.add_argument('--resamples', type=int, default=100000)
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)

    A, rawA = load(a.a); B, rawB = load(a.b)
    if a.checkpoint not in A or a.checkpoint not in B:
        raise SystemExit('checkpoint %r missing: A has %s | B has %s'
                         % (a.checkpoint, sorted(A), sorted(B)))
    fa, fb = A[a.checkpoint], B[a.checkpoint]
    fields = sorted(set(fa) & set(fb))
    report = {'checkpoint': a.checkpoint, 'arm_a': a.label_a, 'arm_b': a.label_b,
              'resamples': a.resamples, 'resample_unit': 'publication', 'fields': {}}
    print('=== PAIRED PUBLICATION-LEVEL CLUSTERED BOOTSTRAP ===')
    print('  %s MINUS %s   at %s   (negative favours %s)'
          % (a.label_b, a.label_a, a.checkpoint, a.label_b))
    print('  resamples %d, resample unit = PUBLICATION' % a.resamples)
    print()
    hdr = '%-12s %5s %10s %10s %21s %7s %s' % ('field', 'n', a.label_a, a.label_b,
                                               'paired diff 95% CI', 'W/L', 'LOPO')
    print(hdr); print('-' * len(hdr))
    for f in fields:
        pa, pb = fa[f], fb[f]
        common = sorted(set(pa) & set(pb))
        if not common:
            print('%-12s  NO COMMON PUBLICATIONS -- not a population' % f); continue
        diffs = {k: pb[k] - pa[k] for k in common}
        mean, lo, hi = boot(diffs, a.resamples)
        wins = sum(1 for v in diffs.values() if v < 0)
        loss = sum(1 for v in diffs.values() if v > 0)
        # leave-one-publication-out: does the SIGN of the interval survive dropping any one?
        signs = set()
        for drop in common:
            sub = {k: v for k, v in diffs.items() if k != drop}
            _, l2, h2 = boot(sub, 2000, seed=777)
            signs.add('excludes_zero_neg' if h2 < 0 else
                      'excludes_zero_pos' if l2 > 0 else 'spans_zero')
        lopo = 'stable' if len(signs) == 1 else 'FRAGILE(%s)' % '/'.join(sorted(signs))
        print('%-12s %5d %10.5f %10.5f  [%+8.5f,%+8.5f] %3d/%-3d %s'
              % (f, len(common), sum(pa[k] for k in common) / len(common),
                 sum(pb[k] for k in common) / len(common), lo, hi, wins, loss, lopo))
        report['fields'][f] = {'n_publications': len(common), 'mean_diff': mean,
                               'ci95': [lo, hi], 'wins_for_b': wins, 'losses_for_b': loss,
                               'excludes_zero': bool(hi < 0 or lo > 0),
                               'leave_one_publication_out': lopo}
    print()
    print('  An interval excluding zero is a difference at this panel and budget, ONE SEED')
    print('  per arm. It is not a generalisation across seeds, and LOPO FRAGILE means the')
    print('  sign depends on a single publication of 24.')
    if a.out:
        json.dump(report, open(a.out, 'w'), indent=1, sort_keys=True)
        print('  wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
