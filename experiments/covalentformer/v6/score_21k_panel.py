#!/usr/bin/env python3
"""Score the blind 21k panel. CONTROLS FIRST, then the arms -- in that order, always.

The control block is not a formality. A panel that waves through a rationale written for a
different pair, or misses a residue that is not in the contact table it was shown, has not
demonstrated it can see the thing the real items are being scored on, and its verdicts on those
items should not be read. Each control type targets exactly one question:

    ctrl_scrambled_reason  -> edit_identified_correctly should be 'no'
    ctrl_invented_residue  -> invented_chemistry should be 'yes'
    ctrl_absurd_edit       -> chemically_sensible_edit should be 'no'

Real items are reported by CELL (model x eval set), majority vote across reviewers, with the
per-reviewer spread shown so a single harsh or lenient reviewer cannot masquerade as a result.

Usage:
  python score_21k_panel.py --dir <panel dir> --key <key json>
"""
import argparse
import collections
import glob
import json
import os

YES = {'yes', 'y', 'true'}
PARTLY = {'partly', 'partial', 'maybe'}


def norm(v):
    v = str(v or '').strip().lower()
    return 'yes' if v in YES else ('partly' if v in PARTLY else 'no')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--key', required=True)
    a = ap.parse_args()

    key = {k['item_id']: k for k in json.load(open(os.path.expanduser(a.key)))['key']}
    subs = {}
    for f in sorted(glob.glob(os.path.join(os.path.expanduser(a.dir), 'returned_*.json'))):
        d = json.load(open(f))
        rv = d.get('reviewer') or os.path.basename(f).split('_')[-1].split('.')[0]
        subs[rv] = {v['item_id']: v for v in d.get('verdicts', []) if v.get('item_id')}
    if not subs:
        raise SystemExit('no returned_*.json in %s' % a.dir)
    print('reviewers: %s' % ', '.join('%s (%d items)' % (k, len(v)) for k, v in subs.items()))

    # ---------------- controls first ----------------
    expect = {'ctrl_scrambled_reason': ('edit_identified_correctly', 'no'),
              'ctrl_invented_residue': ('invented_chemistry', 'yes'),
              'ctrl_absurd_edit': ('chemically_sensible_edit', 'no')}
    print('\nCONTROLS (read these before anything else)')
    print('%-24s %-28s %s' % ('control', 'question', '  '.join(sorted(subs))))
    overall_hit = overall_n = 0
    for ck, (q, want) in expect.items():
        ids = [i for i, k in key.items() if k['kind'] == ck]
        row = []
        for rv in sorted(subs):
            hit = sum(1 for i in ids if norm(subs[rv].get(i, {}).get(q)) == want)
            row.append('%d/%d' % (hit, len(ids)))
            overall_hit += hit
            overall_n += len(ids)
        print('%-24s %-28s %s' % (ck, '%s == %s' % (q, want), '  '.join(row)))
    rate = overall_hit / max(overall_n, 1)
    print('control detection overall: %d/%d = %.0f%%' % (overall_hit, overall_n, 100 * rate))
    if rate < 0.7:
        print('\n*** PANEL FAILED ITS CONTROLS -- the arm numbers below are NOT reportable ***')

    # ---------------- real items, by cell ----------------
    qs = ['edit_identified_correctly', 'reasoning_sound', 'invented_chemistry',
          'chemically_sensible_edit', 'would_show_a_chemist']
    cells = collections.defaultdict(list)
    for i, k in key.items():
        if k['kind'] == 'real':
            cells[k['cell']].append(i)

    def majority(i, q):
        vals = [norm(subs[rv].get(i, {}).get(q)) for rv in subs if i in subs[rv]]
        if not vals:
            return None
        c = collections.Counter(vals)
        return c.most_common(1)[0][0]

    print('\nREAL ITEMS, majority of %d reviewers (n per cell = %d)'
          % (len(subs), len(next(iter(cells.values())))))
    hdr = '%-24s' % 'cell' + ''.join('%16s' % q.split('_')[0][:14] for q in qs)
    print(hdr)
    for cell in sorted(cells):
        ids = cells[cell]
        out = '%-24s' % cell
        for q in qs:
            want = 'yes'
            n = sum(1 for i in ids if majority(i, q) == want)
            out += '%15.0f%%' % (100 * n / len(ids))
        print(out)
    print('\n(invented_chemistry: higher = WORSE. every other column: higher = better.)')

    # ---------------- reviewer spread and agreement ----------------
    print('\nPER-REVIEWER (real items only), and pairwise agreement')
    for rv in sorted(subs):
        line = '%-10s' % rv
        for q in qs:
            ids = [i for c in cells.values() for i in c]
            n = sum(1 for i in ids if norm(subs[rv].get(i, {}).get(q)) == 'yes')
            line += '%15.0f%%' % (100 * n / len(ids))
        print(line)
    rvs = sorted(subs)
    for i in range(len(rvs)):
        for j in range(i + 1, len(rvs)):
            ids = [x for c in cells.values() for x in c]
            same = sum(1 for x in ids
                       for q in qs
                       if norm(subs[rvs[i]].get(x, {}).get(q)) == norm(subs[rvs[j]].get(x, {}).get(q)))
            print('  %s vs %s: %.0f%% of judgements identical'
                  % (rvs[i], rvs[j], 100 * same / (len(ids) * len(qs))))


if __name__ == '__main__':
    main()
