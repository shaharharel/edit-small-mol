"""Unblind the three-way chemist panel and aggregate per arm, with inter-rater agreement.

The panel (compare_pairs_three_way.py) shows each pair's v6, v7 and v8 text as a shuffled A/B/C.
This joins a rater's scores back to the arms through the key and reports per-arm means.

WHY AGREEMENT IS REPORTED FIRST. Our own cohort round found model reviewers agreeing on "would you
make it" while scoring explanation soundness at 0.08 -- i.e. a single model reviewer's score on
reasoning quality is not evidence. So the per-arm table is only worth reading if two independent
raters, blind and run separately, rank the arms the same way. Agreement is printed above the table
on purpose; exact agreement and the share within one point are both given, because these are
3-point ordinal scales where "within 1" is the honest bar.

A rater's `best`/`worst` pick is counted separately from the scales. It is the one judgement that
cannot be reconstructed from the six numbers, and it is also the one most exposed to the length
confound the raters both warned about, so it is never pooled into the means.
"""
import argparse
import collections
import itertools
import json
import os

SCALES = ('prospective', 'edit_match', 'mechanistic', 'chem_sound', 'actionable')


def load_rater(path):
    d = json.load(open(path))
    return d.get('rater', os.path.basename(path)), {c['case']: c for c in d['cases']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--key', default='results/v8/chemist_panel_KEY.json')
    ap.add_argument('--raters', nargs='+', required=True)
    ap.add_argument('--out', default='results/v8/chemist_panel_scored.json')
    a = ap.parse_args()

    key = {k['case']: k for k in json.load(open(a.key))['key']}
    raters = dict(load_rater(p) for p in a.raters)

    # ---- inter-rater agreement, on the raw letters so the key cannot influence it
    agree = {}
    for r1, r2 in itertools.combinations(sorted(raters), 2):
        per = collections.defaultdict(lambda: [0, 0, 0])  # exact, within1, n
        for case in sorted(set(raters[r1]) & set(raters[r2])):
            for letter in 'ABC':
                x, y = raters[r1][case].get(letter), raters[r2][case].get(letter)
                if not x or not y:
                    continue
                for s in SCALES:
                    if s in x and s in y:
                        d = abs(x[s] - y[s])
                        per[s][0] += d == 0
                        per[s][1] += d <= 1
                        per[s][2] += 1
                if 'leak' in x and 'leak' in y:
                    per['leak'][0] += bool(x['leak']) == bool(y['leak'])
                    per['leak'][1] += bool(x['leak']) == bool(y['leak'])
                    per['leak'][2] += 1
        agree['%s_vs_%s' % (r1, r2)] = {
            s: {'exact_pct': round(100.0 * v[0] / max(1, v[2]), 1),
                'within1_pct': round(100.0 * v[1] / max(1, v[2]), 1), 'n': v[2]}
            for s, v in per.items()}

    # ---- per-arm means
    out = {'agreement': agree, 'per_arm': {}, 'best_worst': {}}
    for rname, cases in raters.items():
        acc = collections.defaultdict(lambda: collections.defaultdict(list))
        bw = collections.defaultdict(lambda: collections.Counter())
        for case, rec in cases.items():
            if case not in key:
                continue
            arm_of = key[case]['arm_of_letter']
            for letter, arm in arm_of.items():
                sc = rec.get(letter)
                if not sc:
                    continue
                for s in SCALES:
                    if s in sc:
                        acc[arm][s].append(sc[s])
                if 'leak' in sc:
                    acc[arm]['leak'].append(1.0 if sc['leak'] else 0.0)
            for which in ('best', 'worst'):
                L = rec.get(which)
                if L in arm_of:
                    bw[which][arm_of[L]] += 1
        out['per_arm'][rname] = {
            arm: {s: round(sum(v) / len(v), 2) if s != 'leak' else round(100.0 * sum(v) / len(v), 1)
                  for s, v in d.items() if v}
            for arm, d in acc.items()}
        out['best_worst'][rname] = {k: dict(v) for k, v in bw.items()}

    json.dump(out, open(a.out, 'w'), indent=1)

    print('INTER-RATER AGREEMENT (raw letters, key not used)')
    for pair, d in agree.items():
        print(' ', pair)
        for s, v in d.items():
            print('    %-13s exact %5.1f%%  within1 %5.1f%%  (n=%d)'
                  % (s, v['exact_pct'], v['within1_pct'], v['n']))
    print('\nPER-ARM MEANS (0-2 scales; leak is %% of texts)')
    cols = list(SCALES) + ['leak']
    for rname in sorted(out['per_arm']):
        print(' ', rname)
        print('    %-5s %s' % ('arm', ' '.join('%12s' % c for c in cols)))
        for arm in ('v6', 'v7', 'v8'):
            d = out['per_arm'][rname].get(arm, {})
            print('    %-5s %s' % (arm, ' '.join('%12s' % d.get(c, '-') for c in cols)))
        print('    best :', out['best_worst'][rname].get('best', {}))
        print('    worst:', out['best_worst'][rname].get('worst', {}))
    print('\nwrote', a.out)


if __name__ == '__main__':
    main()
