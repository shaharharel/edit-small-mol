#!/usr/bin/env python3
"""Derive the early-stopping minimum-improvement threshold from MEASURED noise.

The production threshold was 0.5%, PICKED rather than derived. The quantity early stopping
actually tests is a PAIRED difference between two checkpoints scored on the SAME 24 monitoring
publications, so the threshold must be calibrated against the uncertainty of THAT quantity --
not the marginal spread of each checkpoint's value, and emphatically not max-to-min trajectory
wobble, which mixes the systematic post-minimum rise with measurement noise and is not an
uncertainty estimate at all.

Resample unit is the PUBLICATION: 240 monitor rows over 24 publications are not independent.

MEASURED, over the 15 consecutive trained-checkpoint pairs of the four production arms:

    paired paper-clustered SE, as a share of the monitor value
      min 0.204%   MEDIAN 1.299%   max 2.743%
    production threshold                      0.500%   -- below ONE standard error

A threshold below the noise of the quantity it tests lets noise-sized fluctuations reset
patience, so a run continues on nothing. It is the same object as the run that logged `NEW MIN`
and `STOP` on one line, at a 0.4% improvement against a 0.5% bar.

RAISING IT CUTS BOTH WAYS, and the correction should not be applied mechanically: a higher
threshold makes stopping MORE aggressive, because fewer changes count as improvements. What
limits the cost is that the MINIMUM is tracked and restored INDEPENDENTLY of the patience anchor
(`min_observed_ckpt` / `restore_target`), so even a premature stop hands downstream generation
the lowest checkpoint evaluated rather than the anchor. Verified firing in production: the
structure-only arm's anchor is step 39 (1.342606) while its restore target is step 52
(1.336066), which improved by 0.487% -- just under the 0.5% bar.

The SE is heterogeneous and scales with the true difference: m1's 80->81 pair, ONE optimizer
step apart, has an SE of 0.204% because the two models are nearly identical. Pairs at the cadence
early stopping actually uses (half-epoch, ~27 steps) sit at 0.81-1.93%, median ~1.07% -- still
about twice the production threshold.
"""
import json, os, random, statistics as st
A = os.path.expanduser('~/Documents/SARsmith_overnight_artifacts_20261226/rescore_per_paper')
rng = random.Random(20261227)
B = 20000

def boot_paired(diffs, b=B):
    n = len(diffs)
    means = []
    for _ in range(b):
        s = [diffs[rng.randrange(n)] for _ in range(n)]
        means.append(sum(s) / n)
    means.sort()
    return means[int(0.025 * b)], means[int(0.975 * b)], st.pstdev(means)

print('%-6s %-28s %8s %9s %9s %9s' % ('arm', 'consecutive pair', 'd_mean', 'paired_SE', 'rel_SE%', 'CI excl 0'))
all_rel = []
for arm, fn in (('m1', 'MONITOR_RESCORE_M1.json'), ('m2', 'MONITOR_RESCORE_M2.json'),
                ('m3r', 'MONITOR_RESCORE_M3R.json'), ('m3m', 'MONITOR_RESCORE_M3M.json')):
    d = json.load(open(os.path.join(A, fn)))
    cks = [c for c in d['checkpoints'] if c.get('paper_values')]
    # trained checkpoints only, in recorded order; frozen excluded
    cks = [c for c in cks if 'frozen' not in (c.get('label') or c.get('checkpoint') or '').lower()]
    for i in range(1, len(cks)):
        a, b = cks[i - 1], cks[i]
        pa, pb = a['paper_values'], b['paper_values']
        common = sorted(set(pa) & set(pb))
        if len(common) < 5:
            continue
        diffs = [pb[k] - pa[k] for k in common]
        dm = sum(diffs) / len(diffs)
        lo, hi, se = boot_paired(diffs)
        base = a['value']
        rel = 100.0 * se / base
        all_rel.append(rel)
        lab = '%s->%s' % ((a.get('label') or a['checkpoint']).split('_')[-1],
                          (b.get('label') or b['checkpoint']).split('_')[-1])
        print('%-6s %-28s %8.5f %9.5f %9.3f %9s'
              % (arm, lab, dm, se, rel, 'yes' if (lo > 0 or hi < 0) else 'no'))

print()
print('PAIRED standard error as %% of the monitor value, over %d consecutive pairs:' % len(all_rel))
print('   min %.3f%%   median %.3f%%   max %.3f%%' % (min(all_rel), st.median(all_rel), max(all_rel)))
print()
print('A threshold must exceed the noise of the quantity it tests.')
for k in (1, 2, 3):
    print('   %d x median paired SE = %.3f%%' % (k, k * st.median(all_rel)))
print()
print('   production threshold was 0.500%%')
