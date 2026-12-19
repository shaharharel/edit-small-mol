#!/usr/bin/env python
"""Score the hierarchy-availability audit: how much design reasoning is actually in the papers?

REPORTS BOTH WEIGHTINGS. The sample is 10 episodes per fan-out stratum, which is deliberately NOT
the corpus shape (the corpus is 10,341 one-pair episodes against 293 with 21+). So every rate is
given per stratum and then reweighted by the real episode distribution in SAMPLING.json. Quoting
only the unweighted mean would overstate the big episodes 35-fold.

AGREEMENT IS ON THE SAME EPISODES. Each slice was read by two independent raters, so a disagreement
here is two chemists on one paper, not two papers. For a binary level call that makes Cohen's kappa
meaningful; with ten episodes per pair of raters the interval is wide, which is why the pilot plan
treats kappa as a measurement rather than a gate.

A LEVEL COUNTS AS AVAILABLE only when it has text AND a quote. `strategy` additionally counts as
DISTINCT only when the rater set distinct_from_above true -- a strategy that restates the
hypothesis is not a second rung, and conflating the two is how a hierarchy gets manufactured.
"""
from __future__ import annotations

import collections
import glob
import json
import os
import sys

LEVELS = ('objective', 'hypothesis', 'strategy')
OUT = 'data/v9_audit/out'


def filled(d):
    return bool(isinstance(d, dict) and (d.get('text') or '').strip())


def distinct(d):
    return filled(d) and d.get('distinct_from_above') is not False


def load():
    recs = collections.defaultdict(dict)                         # episode_id -> rater -> record
    for f in sorted(glob.glob(os.path.join(OUT, 'stageA_*.json'))):
        rater = os.path.basename(f)[7:-5]
        try:
            data = json.load(open(f))
        except Exception as e:                                   # noqa: BLE001
            print('  (skipped %s: %s)' % (os.path.basename(f), e), file=sys.stderr)
            continue
        for r in (data if isinstance(data, list) else data.get('episodes') or []):
            eid = r.get('episode_id')
            if eid:
                recs[eid][rater] = r
    return recs


def kappa(a, b):
    """Cohen's kappa for two boolean lists."""
    n = len(a)
    if not n:
        return None
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe >= 1.0 else (po - pe) / (1 - pe)


def main():
    packets = {p['episode_id']: p for p in json.load(open('data/v9_audit/stage_A_packets.json'))}
    samp = json.load(open('data/v9_audit/SAMPLING.json'))
    corpus = samp['corpus_episode_distribution']
    total_corpus = sum(corpus.values())
    recs = load()
    print('episodes with >=1 rating: %d of %d' % (len(recs), len(packets)))

    # ---- level availability, per stratum and corpus-weighted -------------------------------
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for eid, byr in recs.items():
        st = packets.get(eid, {}).get('stratum')
        if not st:
            continue
        for r in byr.values():
            per[st]['objective'].append(filled(r.get('objective')))
            per[st]['hypothesis'].append(filled(r.get('hypothesis')))
            per[st]['strategy'].append(filled(r.get('strategy')))
            per[st]['strategy_distinct'].append(distinct(r.get('strategy')))
            per[st]['constraints'].append(bool(r.get('constraints')))
            per[st]['obj_and_hyp'].append(filled(r.get('objective'))
                                          and filled(r.get('hypothesis')))
    keys = ['objective', 'hypothesis', 'strategy', 'strategy_distinct', 'constraints',
            'obj_and_hyp']
    print()
    print('%-18s %s' % ('', ''.join('%12s' % s for s in
                                    ['1', '2-3', '4-8', '9-20', '21+', 'WEIGHTED'])))
    for k in keys:
        cells, wsum, wtot = [], 0.0, 0.0
        for st in ['1', '2-3', '4-8', '9-20', '21+']:
            v = per[st][k]
            if v:
                rate = sum(v) / len(v)
                cells.append('%11.0f%%' % (100 * rate))
                # A stratum absent from SAMPLING.json used to contribute weight 0 SILENTLY,
                # so a whole stratum could vanish from the weighted mean with no trace and the
                # printed "WEIGHTED" column would quietly be a mean over the strata that happened
                # to be keyed. Same defect class as the three removed from aggregate_faithfulness.py
                # (preflight 2). Refuse instead.
                if st not in corpus:
                    raise KeyError(
                        'stratum %r present in the audit sample but absent from the corpus weights '
                        '(%s). A missing stratum must not silently contribute weight 0 to the '
                        'WEIGHTED column -- fix the weights or pass --unweighted.'
                        % (st, sorted(corpus)))
                w = corpus[st]
                wsum += rate * w
                wtot += w
            else:
                cells.append('%12s' % '-')
        cells.append('%11.0f%%' % (100 * wsum / wtot) if wtot else '%12s' % '-')
        print('%-18s %s' % (k, ''.join(cells)))
    print('(corpus episode weights: %s; n=%d)'
          % ({k: corpus[k] for k in ['1', '2-3', '4-8', '9-20', '21+'] if k in corpus},
             total_corpus))

    # ---- joint distribution of levels ------------------------------------------------------
    print()
    print('JOINT distribution of available levels (all ratings pooled, unweighted)')
    joint = collections.Counter()
    for byr in recs.values():
        for r in byr.values():
            key = tuple(l[:3] for l in LEVELS if filled(r.get(l)))
            joint['+'.join(key) if key else 'none'] += 1
    tot = sum(joint.values())
    for k, v in joint.most_common():
        print('  %-22s %4d (%.1f%%)' % (k, v, 100 * v / tot))

    # ---- two-rater agreement on the same episodes ------------------------------------------
    print()
    print('TWO-RATER AGREEMENT (same episodes, independent reads)')
    pairs = collections.defaultdict(lambda: ([], []))
    for eid, byr in recs.items():
        rs = sorted(byr)
        if len(rs) < 2:
            continue
        a, b = byr[rs[0]], byr[rs[1]]
        for k, fn in (('objective', filled), ('hypothesis', filled), ('strategy', filled),
                      ('constraints', lambda d: bool(d))):
            src = (lambda r: r.get('constraints')) if k == 'constraints' else (lambda r, k=k: r.get(k))
            pairs[k][0].append(bool(fn(src(a))))
            pairs[k][1].append(bool(fn(src(b))))
    n_dual = sum(1 for byr in recs.values() if len(byr) >= 2)
    print('  episodes with two reads: %d' % n_dual)
    for k, (A, B) in pairs.items():
        if not A:
            continue
        agree = sum(1 for x, y in zip(A, B) if x == y) / len(A)
        kp = kappa(A, B)
        print('  %-12s exact %5.1f%%  kappa %s  (rater1 %.0f%% vs rater2 %.0f%%)'
              % (k, 100 * agree, ('%.2f' % kp) if kp is not None else ' n/a',
                 100 * sum(A) / len(A), 100 * sum(B) / len(B)))

    # ---- intent_pair_link vs fan-out -------------------------------------------------------
    print()
    print('INTENT-PAIR LINKAGE by episode fan-out (randomly drawn pairs)')
    lk = collections.defaultdict(collections.Counter)
    for eid, byr in recs.items():
        st = packets.get(eid, {}).get('stratum')
        for r in byr.values():
            for l in (r.get('links') or []):
                lk[st][l.get('intent_pair_link')] += 1
    cats = ['explicit', 'paragraph_context', 'series_context', 'inferred', 'unsupported']
    print('%-8s %6s %s' % ('stratum', 'pairs', ''.join('%18s' % c for c in cats)))
    for st in ['1', '2-3', '4-8', '9-20', '21+']:
        c = lk.get(st)
        if not c:
            continue
        n = sum(c.values())
        print('%-8s %6d %s' % (st, n, ''.join('%17.0f%%' % (100 * c[k] / n) for k in cats)))
    allc = collections.Counter()
    for c in lk.values():
        allc.update(c)
    n = sum(allc.values())
    if n:
        print('%-8s %6d %s' % ('ALL', n, ''.join('%17.0f%%' % (100 * allc[k] / n) for k in cats)))
        print('  -> pair-level (explicit+paragraph): %.0f%% | series-or-weaker: %.0f%%'
              % (100 * (allc['explicit'] + allc['paragraph_context']) / n,
                 100 * (allc['series_context'] + allc['inferred'] + allc['unsupported']) / n))

    # ---- intent_class ----------------------------------------------------------------------
    ic = collections.Counter()
    for byr in recs.values():
        for r in byr.values():
            ic[r.get('intent_class')] += 1
    print()
    print('INTENT CLASS: %s' % dict(ic))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
