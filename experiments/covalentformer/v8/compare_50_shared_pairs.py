"""A readable 50-pair slice of the v6/v7/v8 three-way join.

shared_pair_quality.py reports the three contracts over all 775 matched pairs. That answers "how do
the contracts differ on average"; it does not let anyone SEE a difference. This script takes a
seeded, stratified 50-pair sample of the same join, re-runs the same metrics on the slice (so the
slice can be checked against the full set before any of it is believed), and writes the 50 triplets
side by side as markdown for reading.

STRATIFICATION. Two axes that are known to move the text: v8_field (rationale_prospective vs
series_rule -- see the v8_series_rule note: 88.8% of series rows sit on not_a_design_pair pairs) and
the sign of the potency change (losing pairs are where v8's hypothesis_contradicted fires). The
sample holds both marginals at the full set's proportions, so the slice is not a different question.

LENGTH IS STILL THE CONFOUND. mech_per_100w is the number to read, never mechanism_pct.
"""
import argparse
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared_pair_quality import stats, MECH, LABEL, MEASURED, ATTRIB  # noqa: E402

ARMS = ('v6', 'v7', 'v8')


def arm_stats(rows):
    out = {}
    for arm in ARMS:
        by_doc = collections.defaultdict(list)
        for r in rows:
            by_doc[r['doc_id']].append(r[arm])
        out[arm] = stats([r[arm] for r in rows], by_doc)
    return out


def reuse_in_full_context(pick, pool):
    """Reuse is NOT estimable inside a 50-pair slice: the slice holds ~1.3 pairs per paper, so a
    sentence pasted across a paper's 12 pairs looks unique here. Recomputed against every row of
    the sampled rows' own papers, which is the only honest way to read it on a sample."""
    by_doc = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for r in pool:
        for arm in ARMS:
            by_doc[r['doc_id']][arm][r[arm]] += 1
    out = {}
    for arm in ARMS:
        dup = sum(by_doc[r['doc_id']][arm][r[arm]] > 1 for r in pick)
        out[arm] = round(100.0 * dup / max(1, len(pick)), 1)
    return out


def stratum(r):
    d = r.get('potency_change_log10')
    sign = 'na' if d is None else ('loses' if d <= -0.5 else ('gains' if d >= 0.5 else 'flat'))
    return (r.get('v8_field', ''), sign)


def sample(rows, n, seed):
    """Proportional allocation over strata, largest-remainder, deterministic order within stratum."""
    buckets = collections.defaultdict(list)
    for r in rows:
        buckets[stratum(r)].append(r)
    total = len(rows)
    quota, rem = {}, {}
    for k, v in buckets.items():
        exact = n * len(v) / total
        quota[k] = min(len(v), int(exact))
        rem[k] = exact - int(exact)
    for k in sorted(rem, key=lambda k: (-rem[k], k)):
        if sum(quota.values()) >= n:
            break
        if quota[k] < len(buckets[k]):
            quota[k] += 1
    rng = random.Random(seed)
    picked = []
    for k in sorted(buckets):
        v = sorted(buckets[k], key=lambda r: (r['doc_id'], r.get('pair_id_v8') or ''))
        picked += rng.sample(v, quota[k])
    return sorted(picked, key=lambda r: (r['doc_id'], r.get('pair_id_v8') or ''))


def leak_marks(t):
    # findall() returns capture groups (often empty strings) for these patterns -- match the whole
    # span instead so the markdown shows the token that actually fired.
    return {k: [m.group(0) for m in rx.finditer(t)]
            for k, rx in (('label', LABEL), ('measured', MEASURED), ('attrib', ATTRIB))}


def md(rows, slice_stats, full_stats):
    L = ['# v6 / v7 / v8 on the same 50 matched pairs', '',
         'Sampled from the %d-pair three-way join, stratified on (v8_field, potency direction).' % len(rows),
         'Read `mech_per_100w`, not `mechanism_pct`: the contracts differ in length by 3.7x.',
         '`reused_within_paper_pct` for the slice is computed against every row of the sampled',
         "papers, not just the 50 -- inside the slice it would be a sampling artifact.", '',
         '## Metrics, 50-pair slice vs the full join', '',
         '| metric | v6 (50) | v7 (50) | v8 (50) | v6 (all) | v7 (all) | v8 (all) |',
         '|---|---|---|---|---|---|---|']
    for k in slice_stats['v6']:
        L.append('| %s | %s | %s | %s | %s | %s | %s |' % (
            k, *[slice_stats[a][k] for a in ARMS], *[full_stats[a][k] for a in ARMS]))
    L += ['', '## The 50 pairs', '']
    for i, r in enumerate(rows, 1):
        d = r.get('potency_change_log10')
        flags = [f for f in ('probe_only', 'not_a_design_pair', 'hypothesis_contradicted')
                 if r.get('v8_' + f)]
        L += ['### %d. doc %s - %s' % (i, r['doc_id'], r['target'] or '?'),
              '',
              '`%s`  ->  `%s`' % (r['smiles_before'], r['smiles_after']),
              '',
              '%s %s, delta log10 = %s | v6 intent: %s | v8 field: %s%s'
              % (r['assay_type'] or '?', '%s->%s' % (r['label_before'], r['label_after']),
                 'n/a' if d is None else round(d, 2), r.get('v6_intent_type') or '?',
                 r.get('v8_field') or '?', (' | v8 flags: ' + ', '.join(flags)) if flags else ''),
              '',
              '- **v6** (%d w, applies_to n/a): %s' % (len(r['v6'].split()), r['v6']),
              '- **v7** (%d w, applies_to %s): %s'
              % (len(r['v7'].split()), r.get('v7_applies_to') or '?', r['v7']),
              '- **v8** (%d w, applies_to %s): %s'
              % (len(r['v8'].split()), r.get('v8_applies_to') or '?', r['v8']),
              '']
        marks = {a: leak_marks(r[a]) for a in ARMS}
        hit = {a: {k: v for k, v in marks[a].items() if v} for a in ARMS}
        if any(hit.values()):
            L += ['  leak markers: ' + '; '.join('%s %s' % (a, hit[a]) for a in ARMS if hit[a]), '']
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--join', default='results/v8/pair_join_v6_v7_v8.json')
    ap.add_argument('--n', type=int, default=50)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out-json', default='results/v8/compare_50_shared_pairs.json')
    ap.add_argument('--out-md', default='results/v8/compare_50_shared_pairs.md')
    a = ap.parse_args()

    rows = json.load(open(a.join))['rows']
    pick = sample(rows, a.n, a.seed)
    slice_stats, full_stats = arm_stats(pick), arm_stats(rows)
    reuse_full = reuse_in_full_context(pick, rows)
    for arm in ARMS:
        # the in-slice value is a sampling artifact; replace it with the full-paper-context one
        slice_stats[arm]['reused_within_paper_pct'] = reuse_full[arm]
        slice_stats[arm].pop('distinct_pct', None)
        full_stats[arm].pop('distinct_pct', None)

    res = {'n_sampled': len(pick), 'n_pool': len(rows), 'seed': a.seed,
           'n_papers_sampled': len({r['doc_id'] for r in pick}),
           'strata_sampled': {'|'.join(k): v for k, v in
                              sorted(collections.Counter(stratum(r) for r in pick).items())},
           'strata_pool': {'|'.join(k): v for k, v in
                           sorted(collections.Counter(stratum(r) for r in rows).items())},
           'arms_sampled': slice_stats, 'arms_pool': full_stats,
           'pair_ids': [r.get('pair_id_v8') for r in pick]}
    os.makedirs(os.path.dirname(a.out_json), exist_ok=True)
    json.dump(res, open(a.out_json, 'w'), indent=1)
    open(a.out_md, 'w').write(md(pick, slice_stats, full_stats))

    print('%d pairs over %d papers (pool %d)\n' % (len(pick), res['n_papers_sampled'], len(rows)))
    print('%-28s %22s %22s' % ('metric', 'slice (v6/v7/v8)', 'pool (v6/v7/v8)'))
    for k in slice_stats['v6']:
        print('%-28s %22s %22s' % (k, '/'.join(str(slice_stats[x][k]) for x in ARMS),
                                   '/'.join(str(full_stats[x][k]) for x in ARMS)))
    print('\nstrata:', json.dumps(res['strata_sampled']))
    print('wrote', a.out_json, 'and', a.out_md)


if __name__ == '__main__':
    main()
