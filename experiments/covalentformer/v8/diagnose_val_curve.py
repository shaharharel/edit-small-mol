#!/usr/bin/env python3
"""Is the eval-loss rise real, and if so where does it live? Statistics only -- no GPU, no model.

Consumes score_val_rows.py's per-row output and answers the three questions the scalar eval_loss
cannot, for a pair of checkpoints (the minimum and a later one):

M1  IS THE RISE REAL? A paper-clustered, paired bootstrap on the per-row delta. Paired, because the
    same 266 rows are scored by both checkpoints and the row-to-row spread is an order of magnitude
    larger than the effect; clustered by paper, because rows from one paper share a prompt, a
    target and a writing style, so the effective sample size is the 33 PAPERS and not the 266 rows.
    Treating rows as independent is what makes a 0.036 move look like 6 sigma when it is nearer 2.

M3  IS FAN-OUT THE BINDING CONSTRAINT? Within each prompt group of k >= 2 the k rows are k
    acceptable answers to one identical question. `mean_j NLL(y_j) - min_j NLL(y_j)` is therefore
    the penalty the one-to-many structure actually imposes ON THIS MODEL, in nats per token -- and
    it is the exact ceiling on what any set-level or marginal-likelihood objective could recover.
    If this gap is a few hundredths, no such objective is worth building; counting fan-out groups
    cannot tell you that, only scoring them can.

M8  IS THE HYPOTHESIS INVERTED? The rise, split by group size. Rows inside an identical-prompt
    group are indistinguishable at the input, so there is no row feature to memorise and the only
    channel is sharpening onto the group's set, bounded by log k. The UNBOUNDED memorisation
    channel is the k=1 rows. If the rise concentrates there, the fan-out story is backwards.

Also reports the segment split (rationale vs molecule tokens), because a joint arm's loss is two
tasks welded together and they can move in opposite directions.

Usage:
  python diagnose_val_curve.py val_rows.jsonl --from checkpoint-1350 --to checkpoint-1800
"""
import argparse
import collections
import json
import math
import random


def per_token(recs, field='nll', nfield='ntok'):
    return {r['pair']: (r[field] / r[nfield] if r[nfield] else float('nan')) for r in recs}


def cluster_bootstrap(by_doc, n=10000, seed=0):
    """Resample PAPERS with replacement; within a paper keep all its rows. Returns the mean delta,
    its clustered standard error, and a two-sided bootstrap p-value against zero."""
    rng = random.Random(seed)
    docs = list(by_doc)
    obs = sum(sum(v) for v in by_doc.values()) / sum(len(v) for v in by_doc.values())
    means = []
    for _ in range(n):
        pick = [by_doc[docs[rng.randrange(len(docs))]] for _ in docs]
        tot = sum(sum(v) for v in pick)
        cnt = sum(len(v) for v in pick)
        means.append(tot / cnt if cnt else 0.0)
    mu = sum(means) / len(means)
    sd = math.sqrt(sum((m - mu) ** 2 for m in means) / (len(means) - 1))
    # fraction of resamples on the other side of zero, doubled: a sign test on the bootstrap
    side = sum(1 for m in means if (m <= 0) == (obs > 0)) / len(means)
    return obs, sd, min(1.0, 2 * side)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rows')
    ap.add_argument('--from', dest='a', required=True, help='e.g. checkpoint-1350')
    ap.add_argument('--to', dest='b', required=True, help='e.g. checkpoint-1800')
    ap.add_argument('--boots', type=int, default=10000)
    ap.add_argument('--json', default='')
    a = ap.parse_args()

    recs = [json.loads(l) for l in open(a.rows) if l.strip()]
    A = [r for r in recs if r['ckpt'] == a.a]
    B = [r for r in recs if r['ckpt'] == a.b]
    if not A or not B:
        raise SystemExit('missing checkpoint; have %s' % sorted({r['ckpt'] for r in recs}))
    meta = {r['pair']: r for r in A}
    pa, pb = per_token(A), per_token(B)
    shared = [p for p in pa if p in pb]
    print('rows scored by both: %d | papers %d | groups %d'
          % (len(shared), len({meta[p]['doc_id'] for p in shared}),
             len({meta[p]['group'] for p in shared})))

    wa = sum(r['nll'] for r in A) / sum(r['ntok'] for r in A)
    wb = sum(r['nll'] for r in B) / sum(r['ntok'] for r in B)
    print('\ntoken-weighted eval loss: %s %.4f -> %s %.4f  (delta %+.4f)'
          % (a.a, wa, a.b, wb, wb - wa))

    # ---- M1
    by_doc = collections.defaultdict(list)
    for p in shared:
        by_doc[meta[p]['doc_id']].append(pb[p] - pa[p])
    obs, sd, pv = cluster_bootstrap(by_doc, a.boots)
    rows_sd = (math.sqrt(sum((pb[p] - pa[p] - obs) ** 2 for p in shared) / (len(shared) - 1))
               / math.sqrt(len(shared)))
    print('\nM1 paper-clustered paired bootstrap on the per-row delta')
    print('   mean delta %+.4f nats/token | clustered SE %.4f | z %.2f | p %.4f'
          % (obs, sd, obs / sd if sd else float('nan'), pv))
    print('   naive row-independent SE would be %.4f (z %.2f) -- the inflation factor is %.1fx'
          % (rows_sd, obs / rows_sd if rows_sd else float('nan'),
             sd / rows_sd if rows_sd else float('nan')))
    print('   papers worse at %s: %d of %d'
          % (a.b, sum(1 for v in by_doc.values() if sum(v) / len(v) > 0), len(by_doc)))

    # ---- M3
    gp = collections.defaultdict(list)
    for p in shared:
        gp[meta[p]['group']].append(p)
    out_m3 = {}
    for lbl, pt in ((a.a, pa), (a.b, pb)):
        gaps = []
        for g, ps in gp.items():
            if len(ps) < 2:
                continue
            v = [pt[p] for p in ps]
            gaps.append(sum(v) / len(v) - min(v))
        out_m3[lbl] = (sum(gaps) / len(gaps) if gaps else float('nan'), len(gaps))
        print('\nM3 within-group mean-minus-min at %s: %.4f nats/token over %d groups (k>=2)'
              % (lbl, out_m3[lbl][0], out_m3[lbl][1]))
    print('   => the CEILING on any set-level / marginal-likelihood objective, in nats/token.')
    print('   change across the two checkpoints: %+.4f' % (out_m3[a.b][0] - out_m3[a.a][0]))

    # ---- M8
    print('\nM8 the rise, split by prompt-group size')
    buckets = (('k=1 (unique prompt)', lambda k: k == 1),
               ('k=2-4', lambda k: 2 <= k <= 4),
               ('k=5-8', lambda k: 5 <= k <= 8),
               ('k>=9', lambda k: k >= 9))
    m8 = {}
    for name, f in buckets:
        ps = [p for p in shared if f(meta[p]['group_size'])]
        if not ps:
            continue
        d = [pb[p] - pa[p] for p in ps]
        bd = collections.defaultdict(list)
        for p in ps:
            bd[meta[p]['doc_id']].append(pb[p] - pa[p])
        o, s, pvb = cluster_bootstrap(bd, max(2000, a.boots // 5))
        m8[name] = {'rows': len(ps), 'delta': o, 'se': s, 'p': pvb}
        print('   %-20s rows %4d | delta %+.4f | clustered SE %.4f | p %.3f'
              % (name, len(ps), o, s, pvb))
    print('   if the rise sits in k=1, the fan-out story is inverted: those are the only rows with')
    print('   a row-specific target to memorise.')

    # ---- segments
    print('\nsegment split (token-weighted)')
    for seg in ('reason', 'smiles'):
        na, nb_ = sum(r['ntok_' + seg] for r in A), sum(r['ntok_' + seg] for r in B)
        if not na or not nb_:
            continue
        la = sum(r['nll_' + seg] for r in A) / na
        lb = sum(r['nll_' + seg] for r in B) / nb_
        print('   %-7s %.4f -> %.4f (%+.4f) over %d tokens' % (seg, la, lb, lb - la, na))

    if a.json:
        json.dump({'weighted': {a.a: wa, a.b: wb}, 'm1': {'delta': obs, 'se': sd, 'p': pv},
                   'm3': {k: v[0] for k, v in out_m3.items()}, 'm8': m8},
                  open(a.json, 'w'), indent=2)
        print('\nwrote %s' % a.json)


if __name__ == '__main__':
    main()
