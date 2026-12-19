#!/usr/bin/env python3
"""v9.2 vs v9.3 on the MATCHED papers: is the extra pair yield more scientific
decisions, or more enumeration?

The question (lead, 2026-12-19): v9.3 has ~19% more pairs but ~7% fewer episodes.
A pair count can rise two ways -- the extractor found more DECISIONS, or it
enumerated more rows under the decisions it already had. These are not the same
dataset. Episode-balanced yield is the discriminator: pairs per reasoning-bearing
episode rises under enumeration and stays flat under genuine discovery.

Definitions (stated, because every one of them is a choice):
  reasoning-bearing episode : >=1 of objective/hypothesis/strategy has non-null text
  distinct objectives       : distinct normalised objective text within a paper
  prospective hypothesis    : hypothesis text present AND synthesis_status == 'proposed'
                              (a hypothesis the authors had not yet tested)
  parent-rationale combos   : distinct (parent label, episode objective) within a paper
  episode-balanced yield    : pairs / reasoning-bearing episode
No metric here is weighted; all are reported with their raw counts.
"""
import argparse, glob, json, os, re, statistics, collections

def norm(t):
    return re.sub(r'\s+', ' ', (t or '')).strip().lower()[:160]

def levels_populated(e):
    n = 0
    for lv in ('objective', 'hypothesis', 'strategy'):
        d = e.get(lv)
        if isinstance(d, dict) and (d.get('text') or '').strip():
            n += 1
    if isinstance(e.get('constraints'), list):
        for c in e['constraints']:
            if isinstance(c, dict) and (c.get('text') or '').strip():
                n += 1
                break
    return n

def load(root, pat):
    out = {}
    for f in sorted(glob.glob(os.path.join(root, pat))):
        pid = os.path.basename(f).split('__')[0]
        try:
            out[pid] = json.load(open(f))
        except Exception:
            pass
    return out

def measure(rec):
    eps = rec.get('episodes') or []
    m = collections.Counter()
    objs, combos, = set(), set()
    m['episodes'] = len(eps)
    for e in eps:
        pcs = e.get('pair_changes') or []
        m['pairs'] += len(pcs)
        rb = levels_populated(e) > 0
        if rb:
            m['reasoning_episodes'] += 1
            m['pairs_in_reasoning_episodes'] += len(pcs)
        o = norm(((e.get('objective') or {}).get('text')))
        if o:
            objs.add(o)
        h = norm(((e.get('hypothesis') or {}).get('text')))
        if h:
            m['hypothesis_episodes'] += 1
            if (e.get('synthesis_status') or '') == 'proposed':
                m['prospective_hypotheses'] += 1
        for p in pcs:
            b = norm(p.get('before'))
            if b and o:
                combos.add((b, o))
    m['distinct_objectives'] = len(objs)
    m['parent_rationale_combos'] = len(combos)
    return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v93', default='data/v9_3_run_cohort/workspaces/run/out/*__a.json')
    ap.add_argument('--v92', default='data/v9_repr100/workspaces/*/out/*__a.json')
    ap.add_argument('--out', default='data/v9_3_run/episode_yield_comparison.json')
    a = ap.parse_args()

    A = load('', a.v92)
    B = load('', a.v93)
    matched = sorted(set(A) & set(B))
    print('v9.2 papers: %d | v9.3 papers: %d | MATCHED: %d' % (len(A), len(B), len(matched)))
    if not matched:
        print('no matched papers -- check the globs'); return 1

    rows, tot = [], {'v92': collections.Counter(), 'v93': collections.Counter()}
    for pid in matched:
        ma, mb = measure(A[pid]), measure(B[pid])
        rows.append({'paper': pid, 'v92': dict(ma), 'v93': dict(mb)})
        for k, v in ma.items(): tot['v92'][k] += v
        for k, v in mb.items(): tot['v93'][k] += v

    FIELDS = ['episodes', 'reasoning_episodes', 'pairs', 'pairs_in_reasoning_episodes',
              'distinct_objectives', 'hypothesis_episodes', 'prospective_hypotheses',
              'parent_rationale_combos']
    print('\n%-30s %8s %8s %9s' % ('metric', 'v9.2', 'v9.3', 'change'))
    print('-' * 60)
    for k in FIELDS:
        x, y = tot['v92'][k], tot['v93'][k]
        ch = ('%+.1f%%' % (100.0 * (y - x) / x)) if x else 'n/a'
        print('%-30s %8d %8d %9s' % (k, x, y, ch))

    # the discriminator
    print('\n--- episode-balanced yield (the discriminator) ---')
    for lab, key, den in (('pairs per episode', 'pairs', 'episodes'),
                          ('pairs per reasoning-bearing episode',
                           'pairs_in_reasoning_episodes', 'reasoning_episodes'),
                          ('pairs per distinct objective', 'pairs', 'distinct_objectives'),
                          ('pairs per parent-rationale combo', 'pairs', 'parent_rationale_combos')):
        x = tot['v92'][key] / tot['v92'][den] if tot['v92'][den] else 0
        y = tot['v93'][key] / tot['v93'][den] if tot['v93'][den] else 0
        ch = ('%+.1f%%' % (100.0 * (y - x) / x)) if x else 'n/a'
        print('  %-38s %6.2f -> %6.2f  %8s' % (lab, x, y, ch))

    # per-paper paired deltas, so one enumeration matrix cannot carry the result
    print('\n--- per-paper paired deltas (median, and papers moving each way) ---')
    for k in FIELDS + ['pairs_per_reasoning_episode']:
        ds = []
        for r in rows:
            if k == 'pairs_per_reasoning_episode':
                fa = r['v92'].get('reasoning_episodes', 0)
                fb = r['v93'].get('reasoning_episodes', 0)
                if not fa or not fb: continue
                d = (r['v93'].get('pairs_in_reasoning_episodes', 0) / fb -
                     r['v92'].get('pairs_in_reasoning_episodes', 0) / fa)
            else:
                d = r['v93'].get(k, 0) - r['v92'].get(k, 0)
            ds.append(d)
        up = sum(1 for d in ds if d > 0); dn = sum(1 for d in ds if d < 0)
        print('  %-34s median %+7.2f   up %2d / down %2d / flat %2d'
              % (k, statistics.median(ds) if ds else 0, up, dn, len(ds) - up - dn))

    # trimmed: drop the largest-pair paper in each version, to test matrix dominance
    big = max(rows, key=lambda r: r['v93'].get('pairs', 0))
    print('\n  largest v9.3 paper: %s (%d pairs v9.3 vs %d v9.2)'
          % (big['paper'], big['v93'].get('pairs', 0), big['v92'].get('pairs', 0)))
    tp92 = tot['v92']['pairs'] - big['v92'].get('pairs', 0)
    tp93 = tot['v93']['pairs'] - big['v93'].get('pairs', 0)
    print('  pairs excluding it: %d -> %d  (%+.1f%%, vs %+.1f%% with it)'
          % (tp92, tp93, 100.0 * (tp93 - tp92) / tp92,
             100.0 * (tot['v93']['pairs'] - tot['v92']['pairs']) / tot['v92']['pairs']))

    json.dump({'matched_papers': len(matched), 'totals': {k: dict(v) for k, v in tot.items()},
               'per_paper': rows, 'definitions': __doc__},
              open(a.out, 'w'), indent=1)
    print('\nwritten:', a.out)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
