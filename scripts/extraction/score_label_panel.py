#!/usr/bin/env python3
"""Unblind the literature-vs-crystal LABEL panel and report per reviewer and pooled.

    python score_label_panel.py --panel ~/Downloads/covalentformer_labelling_task/labels_lit_vs_crystal

WHY PER-REVIEWER COLUMNS ARE NOT OPTIONAL. This project has seen one arm score 25.6% and 12.5% on
the same field across two panels -- drift larger than the gap between the arms being compared. A
pooled number without its spread is how that happened, so every field prints per reviewer and the
pooled column is the last one, not the only one.

THE CASE-LEVEL FIELDS ARE THE DECISION. `more_useful` ranks the two label families;
`relationship` and `merged_would_be_better` say whether they can be combined at all. A family can
lose the ranking and still be worth keeping if reviewers call the pair complementary, which is
exactly the outcome the joint training arm would be failing to exploit.
"""
import argparse
import collections
import glob
import json
import os
import re

TRI = ['about_the_pocket', 'verifiable_against_table']
BOOL = ['has_design_intent']


def truthy(v):
    return v is True or str(v).strip().lower() in ('yes', 'true', '1')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', required=True)
    ap.add_argument('--key', default=None, help='defaults to <panel>_KEY.json beside the folder')
    a = ap.parse_args()
    panel = os.path.expanduser(a.panel.rstrip('/'))
    key = json.load(open(os.path.expanduser(a.key or (panel + '_KEY.json'))))
    fams = sorted({v for s in key.values() for v in s.values()})
    slots = sorted({s for v in key.values() for s in v})

    files = []
    for f in sorted(glob.glob(os.path.join(panel, 'score_out', '*.json'))):
        m = re.search(r'batch_(\d+)_rev([A-Z])', os.path.basename(f))
        if not m:
            continue
        try:
            files.append((m.group(2), m.group(1), json.load(open(f))))
        except Exception as e:
            print('  !! %s unreadable: %s' % (os.path.basename(f), e))
    if not files:
        print('no reviewer files in %s/score_out' % panel)
        return 1
    revs = sorted({r for r, _b, _d in files})
    print('panel %s\nfamilies: %s\ncases: %d   reviewer-files: %d   reviewers: %s\n'
          % (os.path.basename(panel), ', '.join(fams), len(key), len(files), ', '.join(revs)))

    tri = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    bl = collections.defaultdict(lambda: collections.defaultdict(list))
    use = collections.defaultdict(list)
    seen = collections.Counter()
    pref, rel, merged = collections.Counter(), collections.Counter(), collections.Counter()

    for rev, _b, d in files:
        for cid, case in d.items():
            if cid not in key or not isinstance(case, dict):
                continue
            for slot, fam in key[cid].items():
                v = case.get(slot)
                if not isinstance(v, dict):
                    continue
                seen[(fam, rev)] += 1
                for f in TRI:
                    x = str(v.get(f) or '').strip().lower()
                    if x in ('yes', 'partly', 'no'):
                        tri[f][(fam, rev)][x] += 1
                for f in BOOL:
                    if v.get(f) is not None:
                        bl[f][(fam, rev)].append(truthy(v.get(f)))
                u = v.get('useful_for_decision')
                if isinstance(u, (int, float)) and 1 <= u <= 5:
                    use[(fam, rev)].append(float(u))
            mu = case.get('more_useful')
            pref[key[cid].get(mu, 'none') if mu in slots else 'none'] += 1
            r = str(case.get('relationship') or '').strip().lower()
            rel[r if r in ('redundant', 'complementary', 'contradictory', 'unrelated')
                else 'unscored'] += 1
            merged['yes' if truthy(case.get('merged_would_be_better')) else 'no'] += 1

    print('slots judged per family: %s' % '  '.join(
        '%s=%d' % (f, sum(n for (ff, _r), n in seen.items() if ff == f)) for f in fams))

    for f in TRI:
        print('\n%s' % f)
        print('%-12s %-9s %7s %7s %7s %6s' % ('family', 'reviewer', 'yes', 'partly', 'no', 'n'))
        for fam in fams:
            tot = collections.Counter()
            for r in revs:
                c = tri[f].get((fam, r))
                if not c:
                    continue
                n = sum(c.values())
                tot += c
                print('%-12s %-9s %6.0f%% %6.0f%% %6.0f%% %6d'
                      % (fam, 'rev' + r, 100.0 * c['yes'] / n, 100.0 * c['partly'] / n,
                         100.0 * c['no'] / n, n))
            n = sum(tot.values())
            if n:
                print('%-12s %-9s %6.0f%% %6.0f%% %6.0f%% %6d  <-- pooled'
                      % (fam, '', 100.0 * tot['yes'] / n, 100.0 * tot['partly'] / n,
                         100.0 * tot['no'] / n, n))

    for f in BOOL:
        print('\n%s' % f)
        print('%-12s %s %9s' % ('family', ' '.join('%8s' % ('rev' + r) for r in revs), 'pooled'))
        for fam in fams:
            cells, allv = [], []
            for r in revs:
                v = bl[f].get((fam, r), [])
                allv += v
                cells.append('%7.0f%%' % (100 * sum(v) / len(v)) if v else '      --')
            print('%-12s %s %8s  (n=%d)'
                  % (fam, ' '.join(cells),
                     '%6.0f%%' % (100 * sum(allv) / len(allv)) if allv else '--', len(allv)))

    print('\nuseful_for_decision (1-5)')
    print('%-12s %s %9s' % ('family', ' '.join('%8s' % ('rev' + r) for r in revs), 'pooled'))
    for fam in fams:
        cells, allv = [], []
        for r in revs:
            v = use.get((fam, r), [])
            allv += v
            cells.append('%8.2f' % (sum(v) / len(v)) if v else '      --')
        print('%-12s %s %8s  (n=%d)'
              % (fam, ' '.join(cells), '%6.2f' % (sum(allv) / len(allv)) if allv else '--',
                 len(allv)))
    # a mean of 3 can be all-3s or half-1s-half-5s, and those are different label sets
    print('\nuseful_for_decision distribution')
    for fam in fams:
        allv = [x for r in revs for x in use.get((fam, r), [])]
        if allv:
            c = collections.Counter(int(x) for x in allv)
            print('  %-11s %s' % (fam, '  '.join('%d:%3d' % (k, c.get(k, 0))
                                                 for k in range(1, 6))))

    def tally(name, counter, order):
        n = sum(counter.values())
        if not n:
            return
        print('\n%s  (n=%d)' % (name, n))
        for k in order:
            if counter.get(k):
                print('  %-15s %4d  %5.0f%%' % (k, counter[k], 100.0 * counter[k] / n))

    tally('more_useful', pref, list(fams) + ['none'])
    tally('relationship', rel, ['redundant', 'complementary', 'contradictory', 'unrelated',
                                'unscored'])
    tally('merged_would_be_better', merged, ['yes', 'no'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
