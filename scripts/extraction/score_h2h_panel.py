#!/usr/bin/env python3
"""Unblind a head-to-head panel and report each arm's rates, per reviewer and pooled.

TWO PASSES, SCORED SEPARATELY ON PURPOSE. The correctness pass asks whether a rationale is true
(does it describe the edit the model itself made; are its cited contacts real). The usefulness pass
asks whether it is worth anything (is it about the pocket; would it change what you synthesise).
They are deliberately not one rubric: the two arms were trained on different language -- 99% of
g3+g4's labels name a residue against 10% of sarlitA's -- so a reviewer scoring both at once marks
pocket-relatedness down for being WRONG rather than for being off-topic, and the question we are
asking is whether the difference in voice matters, not whether one voice is more clinical.

WHY SLOT TALLIES IN REVIEWER NOTES MEAN NOTHING. Slot A is a different arm on different cases --
17 of 30 for one arm here -- so "A won 10/15" is a fact about the shuffle. Only this script, which
holds the key, can turn slot rates into arm rates. Reviewer prose about slots is ignored.

INTER-REVIEWER SPREAD IS REPORTED, NOT AVERAGED AWAY. This project has seen one arm score 25.6%
and 12.5% on `would_show_a_chemist` across two panels -- drift larger than the gap between arms.
A pooled number without its spread is how that happened, so every field prints per reviewer.

    python score_h2h_panel.py --panel ~/Downloads/.../h2h_sarlitAB_vs_g3g4
"""
import argparse
import collections
import glob
import json
import os
import re

BOOL_FIELDS = ['edit_identified_correctly', 'atom_attribution_ok', 'invented_chemistry',
               'chemically_sensible_edit', 'would_show_a_chemist']
# invented_chemistry is the one field where TRUE is BAD. Reported as-is with a marker rather than
# silently inverted, because a flipped sign in a results table is unrecoverable after the fact.
WORSE_IF_TRUE = {'invented_chemistry'}


def load(pattern, panel):
    out = []
    for f in sorted(glob.glob(os.path.join(panel, 'score_out', pattern))):
        base = os.path.basename(f)
        m = re.search(r'batch_(\d+)_rev([A-Z])', base)
        if not m:
            continue
        try:
            d = json.load(open(f))
        except Exception as e:
            print('  !! %s unreadable: %s' % (base, e))
            continue
        out.append((m.group(2), m.group(1), d, base))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', required=True)
    ap.add_argument('--key', default=None, help='defaults to <panel>_KEY.json beside the folder')
    a = ap.parse_args()
    panel = os.path.expanduser(a.panel.rstrip('/'))
    key_path = a.key or (panel + '_KEY.json')
    key = json.load(open(os.path.expanduser(key_path)))
    arms = sorted({v for slots in key.values() for v in slots.values()})
    # Slots are read off the key rather than assumed to be A and B: the panel builder now takes any
    # number of arms, and a hard-wired ('A', 'B') membership test silently scored a three-arm
    # panel's third slot as "none" in best_overall and more_useful -- an arm can't win a vote the
    # tally does not recognise.
    slots = sorted({s for v in key.values() for s in v})
    print('panel %s\narms: %s\ncases: %d\nslot balance (arm x slot)'
          % (os.path.basename(panel), ', '.join(arms), len(key)))
    for m in arms:
        print('  %-18s %s' % (m, '  '.join(
            '%s:%d' % (s, sum(1 for v in key.values() if v.get(s) == m)) for s in slots)))
    print()

    # ---------- correctness pass ----------
    corr = load('batch_*_rev*.json', panel)
    corr = [c for c in corr if not c[3].startswith('usefulness')]
    if corr:
        print('=' * 78)
        print('CORRECTNESS & GROUNDEDNESS   (%d reviewer-files)' % len(corr))
        print('=' * 78)
        acc = collections.defaultdict(lambda: collections.defaultdict(list))
        for rev, _b, d, _f in corr:
            for cid, case in d.items():
                if cid not in key:
                    continue
                for slot, arm in key[cid].items():
                    v = (case or {}).get(slot)
                    if not isinstance(v, dict):
                        continue
                    for fld in BOOL_FIELDS:
                        if isinstance(v.get(fld), bool):
                            acc[fld][(arm, rev)].append(v[fld])
        revs = sorted({r for f in acc for (_a, r) in acc[f]})
        print('%-28s %-14s %s %9s' % ('field', 'arm',
                                      ' '.join('%7s' % ('rev' + r) for r in revs), 'pooled'))
        for fld in BOOL_FIELDS:
            if fld not in acc:
                continue
            tag = fld + (' (lower=better)' if fld in WORSE_IF_TRUE else '')
            for i, arm in enumerate(arms):
                cells, allv = [], []
                for r in revs:
                    v = acc[fld].get((arm, r), [])
                    allv += v
                    cells.append('%6.0f%%' % (100 * sum(v) / len(v)) if v else '     --')
                print('%-28s %-14s %s %8s  (n=%d)'
                      % (tag if i == 0 else '', arm, ' '.join('%7s' % c for c in cells),
                         '%5.0f%%' % (100 * sum(allv) / len(allv)) if allv else '--', len(allv)))
            print()
        # head-to-head preference
        pref = collections.Counter()
        for rev, _b, d, _f in corr:
            for cid, case in d.items():
                if cid not in key:
                    continue
                bo = (case or {}).get('best_overall')
                pref[key[cid].get(bo, 'none') if bo in slots else 'none'] += 1
        tot = sum(pref.values())
        if tot:
            print('best_overall:  ' + '   '.join(
                '%s %d (%.0f%%)' % (k, pref[k], 100.0 * pref[k] / tot)
                for k in list(arms) + ['none']))

    # ---------- usefulness pass ----------
    use = load('usefulness_batch_*_rev*.json', panel)
    if use:
        print('\n' + '=' * 78)
        print('USEFULNESS & POCKET-RELATEDNESS   (%d reviewer-files)' % len(use))
        print('=' * 78)
        pocket = collections.defaultdict(lambda: collections.Counter())
        score = collections.defaultdict(list)
        pref = collections.Counter()
        for rev, _b, d, _f in use:
            for cid, case in d.items():
                if cid not in key:
                    continue
                for slot, arm in key[cid].items():
                    v = (case or {}).get(slot)
                    if not isinstance(v, dict):
                        continue
                    p = str(v.get('about_the_pocket') or '').lower()
                    if p in ('yes', 'partly', 'no'):
                        pocket[(arm, rev)][p] += 1
                    u = v.get('useful_for_decision')
                    if isinstance(u, (int, float)) and 1 <= u <= 5:
                        score[(arm, rev)].append(float(u))
                mu = (case or {}).get('more_useful')
                pref[key[cid].get(mu, 'none') if mu in slots else 'none'] += 1

        revs = sorted({r for (_a, r) in list(pocket) + list(score)})
        print('about_the_pocket')
        print('%-16s %-10s %7s %7s %7s %6s' % ('arm', 'reviewer', 'yes', 'partly', 'no', 'n'))
        for arm in arms:
            tot = collections.Counter()
            for r in revs:
                c = pocket.get((arm, r))
                if not c:
                    continue
                n = sum(c.values())
                tot += c
                print('%-16s %-10s %6.0f%% %6.0f%% %6.0f%% %6d'
                      % (arm, 'rev' + r, 100.0 * c['yes'] / n, 100.0 * c['partly'] / n,
                         100.0 * c['no'] / n, n))
            n = sum(tot.values())
            if n:
                print('%-16s %-10s %6.0f%% %6.0f%% %6.0f%% %6d  <-- pooled'
                      % (arm, '', 100.0 * tot['yes'] / n, 100.0 * tot['partly'] / n,
                         100.0 * tot['no'] / n, n))
        print('\nuseful_for_decision (1-5)')
        print('%-16s %s %9s' % ('arm', ' '.join('%8s' % ('rev' + r) for r in revs), 'pooled'))
        for arm in arms:
            cells, allv = [], []
            for r in revs:
                v = score.get((arm, r), [])
                allv += v
                cells.append('%8.2f' % (sum(v) / len(v)) if v else '      --')
            print('%-16s %s %8s  (n=%d)'
                  % (arm, ' '.join(cells), '%6.2f' % (sum(allv) / len(allv)) if allv else '--',
                     len(allv)))
        # distribution, because a mean of 3 can be all-3s or half-1s-half-5s
        print('\nuseful_for_decision distribution')
        for arm in arms:
            allv = [x for r in revs for x in score.get((arm, r), [])]
            if not allv:
                continue
            c = collections.Counter(int(x) for x in allv)
            print('  %-14s %s' % (arm, '  '.join('%d:%2d' % (k, c.get(k, 0)) for k in range(1, 6))))
        tot = sum(pref.values())
        if tot:
            print('\nmore_useful:  ' + '   '.join(
                '%s %d (%.0f%%)' % (k, pref[k], 100.0 * pref[k] / tot)
                for k in list(arms) + ['none']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
