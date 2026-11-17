#!/usr/bin/env python
"""THE ZAP70 head-to-head table, with every qualification the numbers actually carry.

WHY A PRODUCER AND NOT A REPORT. The comparison has been quoted several times in prose and the
numbers live only in my messages. This build has been bitten by exactly that: the rung-3 corpus
is an ORPHAN ARTIFACT whose builder does not exist on disk (#84's failure mode), and recovering
its prompt format cost a full tick and three wrong reconstructions. Anything that gets quoted
should have a script that regenerates it.

FOUR THINGS THIS PRINTS THAT PROSE KEPT DROPPING:

1. SEED RANGES, never a single cell. CovRXN's scratch arm reads 7.14-17.86% across three
   training seeds; quoting 17.86 alone is the #243 error (an arm ordering that was a property of
   one seed). Arms with one seed are labelled n=1 and must not be ranked against multi-seed arms.

2. THE COPY FLOOR IS THE LOAD-BEARING CONTROL. The RANDOM floor draws from the covalent training
   pool and returns 0.00% in every arm -- not because models are good but because a ZAP70 active
   is essentially absent from any library we can draw from. It certifies "not chance" and CANNOT
   rank arms. The COPY floor is 0.00% BY CONSTRUCTION (the seed is excluded from its own target
   set), so a non-zero value there indicts the harness.

3. EFFECTIVE k, not nominal k. Cohorts are generated at k=10 but yield a mean of only ~5.4-5.6
   UNIQUE parseable molecules per seed, so every "@k=10" figure is really @k~5.5. Printed per arm.

4. THE COVALENT MISMATCH. 248 of the 280 ChEMBL ZAP70 actives carry NO warhead, so on the FULL
   view a covalent generator is scored against chemistry it was never trained to make and its
   ceiling is capped at 11.4% before it generates anything. Both views are printed side by side.

NOT PRINTED, DELIBERATELY: any p-value across arms. The paired McNemar values computed earlier
were measured at a single training seed and did not survive replication; re-deriving them per
seed is a separate job and quoting the old ones here would relaunder them.
"""
from __future__ import annotations
import os, sys, json, glob, re, argparse, statistics


def collect(pattern, view):
    """arm -> {seed: summary}. Seed defaults to the original 20260921 when unlabelled."""
    out = {}
    suffix = '_loo_%s.json' % view
    for f in sorted(glob.glob(pattern)):
        if not f.endswith(suffix):
            continue
        nm = os.path.basename(f)[:-len(suffix)]
        m = re.match(r'(.+?)_(?:s(\d+)_)?p(\d)$', nm)
        if not m:
            continue
        arm, seed, pocket = m.group(1), m.group(2) or '20260921', m.group(3)
        # POOL THE `_e3` REPLICATES WITH THE ORIGINAL. `LLM_rung3op` (seed 20260921) and
        # `LLM_rung3op_e3_s{101,303}` are the SAME configuration -- the original ran 3 epochs
        # too; `_e3` only marks that the flag was passed EXPLICITLY after I discovered the log
        # never recorded --epochs. Leaving them split would report one 3-seed arm as a 1-seed
        # arm plus a 2-seed arm and hide the real spread, which is the opposite of the point.
        arm = re.sub(r'_e3$', '', arm)
        if pocket != '0':
            continue                      # p1/p2 are the pocket-spread probe, reported separately
        out.setdefault(arm, {})[seed] = json.load(open(f))
    return out


def uniq_k(cohort_path):
    """Mean UNIQUE parseable generations per seed -- the EFFECTIVE k."""
    try:
        recs = json.load(open(cohort_path))['records']
    except Exception:
        return None
    n = []
    for r in recs:
        cs = r.get('canon_k')
        if cs is None:
            cs = []
            for g in (r.get('gen_smiles_k') or []):
                if g:
                    cs.append(g.split('Analogue:')[-1].strip() if 'Analogue:' in g else g)
        n.append(len({c for c in cs if c}))
    return statistics.mean(n) if n else None


def render(view, res, resdir):
    print('\n=== VIEW: %s ==='
          % ('FULL (all 280 actives; 248 of them NON-covalent)' if view == 'full'
             else 'COVALENT-ONLY (the 32 actives carrying a warhead)'))
    print('%-26s %-18s %7s %8s %9s' % ('arm', 'exact@k per seed', 'range', 'copy', 'eff_k'))
    for arm in sorted(res):
        per = res[arm]
        vals = {s: 100 * d['model']['exact'] for s, d in per.items()}
        cop = statistics.mean(100 * d['model']['copy_rate'] for d in per.values())
        ks = [uniq_k(os.path.join(resdir, '%s_%sp0.json'
                                  % (arm, '' if s == '20260921' else 's%s_' % s)))
              for s in per]
        ks = [k for k in ks if k]
        cells = ' '.join('%.1f' % vals[s] for s in sorted(vals))
        rng = ('%.1f-%.1f' % (min(vals.values()), max(vals.values()))
               if len(vals) > 1 else 'n=1 ONLY')
        print('  %-24s %-18s %7s %7.1f%% %8s'
              % (arm, cells, rng, cop, ('%.1f' % statistics.mean(ks)) if ks else '-'))
        # the floors, from the SAME files -- a panel and its null from one checkpoint
        cf = max(100 * d['copy']['exact'] for d in per.values())
        rf = max(100 * d['random']['exact'] for d in per.values())
        if cf > 0:
            print('      *** COPY FLOOR %.2f%% -- must be 0.00%% by construction. HARNESS BUG.' % cf)
        if rf > 0:
            print('      note: RANDOM floor %.2f%% (normally 0.00%%)' % rf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results/zap70')
    a = ap.parse_args()
    pat = os.path.join(a.results, '*.json')
    any_seen = False
    for view in ('full', 'cov'):
        res = collect(pat, view)
        if not res:
            continue
        any_seen = True
        render(view, res, a.results)
    if not any_seen:
        sys.exit('FATAL: no *_loo_{full,cov}.json under %r -- nothing to table.' % a.results)
    print('\nREAD THE TABLE WITH THESE, they are properties of the test and not footnotes:')
    print('  * COPY floor is 0.00%% BY CONSTRUCTION; RANDOM floor is 0.00%% BY NECESSITY and')
    print('    cannot rank arms. Differences between arms rest on the COPY floor alone.')
    print('  * eff_k is the mean UNIQUE parseable generations per seed. It is ~5.5, not 10, so')
    print('    every column above is @k~5.5 and the per-attempt rate is ~2x the figure shown.')
    print('  * FULL caps a covalent generator at 11.4%% before it generates anything.')
    print('  * Arms marked "n=1 ONLY" have ONE training seed and must not be ranked against')
    print('    multi-seed arms -- that is exactly how a seed outlier became a headline once.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
