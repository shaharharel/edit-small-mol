#!/usr/bin/env python3
"""Join the returned mol1 arm-comparison reviews to the key and report each axis PER ARM.

    python score_mol1_arm_compare.py --task-dir TASK --key mol1_arm_compare_KEY_DO_NOT_SHIP.json
    python score_mol1_arm_compare.py --task-dir TASK --key K.json --per-reviewer

The three axes are the round-2 ones, and they map onto the question asked of this round:

    molecule_is_sound_analogue   the CHEMISTRY
    claim_matches_molecule       the REASONING
    would_make_it                the verdict that matters commercially

REPORTED PER REVIEWER AS WELL AS POOLED, ALWAYS. On the mol1 round-1 panel the three reviewers put
attribution at 48% / 52% / 77% on identical pages, and on the intent panel `intent_is_useful` at
0.000 / 0.294 / 0.579 -- in both cases a spread wider than any difference between the arms. A
pooled number quoted without that spread has been wrong before.

FISHER RATHER THAN A CHI-SQUARE, because `would_make_it` was 3/181 on round 1 and these cells stay
small. Items produced by more than one arm are excluded from the per-arm rates, since one page
judged once cannot be evidence for two arms; they are counted and reported separately.
"""
import argparse
import collections
import glob
import json
import os
import re

AXES = ['molecule_is_sound_analogue', 'claim_matches_molecule', 'would_make_it']


def load_reviews(task_dir):
    """{reviewer: {item_id: verdicts}} from score_out/batch_NN_revX.json."""
    out = collections.defaultdict(dict)
    pat = os.path.join(task_dir, 'score_out', 'batch_*_rev*.json')
    for p in sorted(glob.glob(pat)):
        m = re.search(r'rev([A-Z])', os.path.basename(p))
        if not m:
            continue
        d = json.load(open(p))
        items = d.get('items') or d.get('cases') or {k: v for k, v in d.items()
                                                     if k != 'summary'}
        for k, v in items.items():
            if isinstance(v, dict):
                out[m.group(1)][k] = v
    return out


def fisher(a, b, c, d):
    """Two-sided Fisher exact on [[a,b],[c,d]]; returns None if scipy is absent."""
    try:
        from scipy.stats import fisher_exact
    except ImportError:
        return None
    return fisher_exact([[a, b], [c, d]])[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task-dir', required=True)
    ap.add_argument('--key', required=True)
    ap.add_argument('--per-reviewer', action='store_true')
    ap.add_argument('--out')
    a = ap.parse_args()

    key = json.load(open(os.path.expanduser(a.key)))
    reviews = load_reviews(os.path.expanduser(a.task_dir))
    if not reviews:
        raise SystemExit('no score_out/batch_*_rev*.json found under %s' % a.task_dir)

    tally = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    unmapped, multi = 0, 0
    for rev, items in reviews.items():
        for iid, v in items.items():
            k = key.get(iid)
            if k is None:
                unmapped += 1
                continue
            arms = k.get('arms') or []
            if len(arms) != 1:
                multi += 1
                continue
            for scope in ('ALL', rev):
                t = tally[(scope, arms[0])]
                for ax in AXES:
                    if isinstance(v.get(ax), bool):
                        t[ax][1] += 1
                        t[ax][0] += bool(v[ax])

    if unmapped:
        print('WARNING: %d judged items are not in the key -- wrong key for this task?\n'
              % unmapped)
    if multi:
        print('%d judgements on pages produced by more than one arm, excluded from per-arm '
              'rates.\n' % multi)

    arms = sorted({arm for scope, arm in tally if scope == 'ALL'})
    w = max(len(x) for x in AXES) + 2

    def show(scope, label):
        print(label)
        print('  %-12s %s' % ('arm', ''.join(x.replace('_', ' ')[:w - 1].rjust(w)
                                             for x in AXES)))
        for arm in arms:
            t = tally.get((scope, arm))
            if not t:
                continue
            print('  %-12s %s' % (arm, ''.join(
                ('%.3f' % (t[x][0] / t[x][1]) if t[x][1] else '-').rjust(w) for x in AXES)))
            print('  %-12s %s' % ('', ''.join(
                ('%d/%d' % (t[x][0], t[x][1])).rjust(w) for x in AXES)))
        print()

    show('ALL', 'POOLED over %d reviewer(s): %s' % (len(reviews), ', '.join(sorted(reviews))))
    if a.per_reviewer:
        for rev in sorted(reviews):
            show(rev, 'reviewer %s alone' % rev)

    if len(arms) == 2:
        x, y = arms
        print('Fisher exact, %s vs %s (two-sided):' % (x, y))
        for ax in AXES:
            tx, ty = tally[('ALL', x)][ax], tally[('ALL', y)][ax]
            p = fisher(tx[0], tx[1] - tx[0], ty[0], ty[1] - ty[0])
            print('  %-28s p = %s' % (ax, 'scipy not installed' if p is None else '%.4f' % p))
        print()

    print('Quote the per-reviewer spread alongside any pooled number: it has exceeded the '
          'between-arm\ndifference on both previous mol1 and intent panels.')

    if a.out:
        json.dump({'%s|%s' % (s, arm): {x: tally[(s, arm)][x] for x in AXES}
                   for (s, arm) in tally}, open(a.out, 'w'), indent=1)
        print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
