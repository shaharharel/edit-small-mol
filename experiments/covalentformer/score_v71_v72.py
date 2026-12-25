"""Unblind and score the v7.1-vs-v7.2 head-to-head.

Reports each round's rates side by side on the SAME pairs, so a difference cannot be explained by
one round having drawn easier papers -- which is the whole reason this round exists.

Two controls are printed before any result, because either one invalidates the rest:

  SLOT BIAS     If judges prefer whichever explanation sits in slot A, the preference is about
                position, not content. Slot assignment was randomised ~50/50, so a large A-vs-B
                skew that does NOT track provenance is a red flag.
  EMPTY SPLIT   Items where one side declined to answer are reported separately. Mixing them in
                lets "gave any answer at all" masquerade as "gave a better answer".
"""
import collections
import glob
import json
import os
import sys


def main(key_path, verdict_glob):
    key = {k['item_id']: k for k in json.load(open(key_path))}
    rows = []
    for f in sorted(glob.glob(verdict_glob)):
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get('item_id') in key:
                rows.append(r)
    seen = {}
    for r in rows:                      # last write wins if a judge repeated an item
        seen[r['item_id']] = r
    rows = list(seen.values())
    print('judged %d of %d items\n' % (len(rows), len(key)))
    if not rows:
        return

    # ---- control 1: slot bias
    slot = collections.Counter(r.get('more_useful') for r in rows)
    print('CONTROL -- slot preference (A and B are randomised, so this should be near even)')
    tot = sum(slot[k] for k in ('A', 'B'))
    print('  A %d | B %d | equal %d | neither %d%s\n'
          % (slot['A'], slot['B'], slot['equal'], slot['neither'],
             '   -> A-share %.0f%%' % (100 * slot['A'] / tot) if tot else ''))

    def side(r, which):                  # which round sat in slot A / B for this item
        return key[r['item_id']]['A_is'] if which == 'A' else key[r['item_id']]['B_is']

    # ---- split out the items where one side is empty
    def is_empty_item(r):
        k = key[r['item_id']]
        return k['v71_empty'] or k['v72_empty']
    both = [r for r in rows if not is_empty_item(r)]
    emp = [r for r in rows if is_empty_item(r)]

    def pref(rs):
        c = collections.Counter()
        for r in rs:
            m = r.get('more_useful')
            if m in ('A', 'B'):
                c[side(r, m)] += 1
            else:
                c[m] += 1
        return c

    print('PREFERENCE -- both sides gave a reason (%d items)' % len(both))
    c = pref(both)
    n = sum(c.values())
    for k in ('v7.1', 'v7.2', 'equal', 'neither'):
        if c[k]:
            print('  %-8s %4d  (%.1f%%)' % (k, c[k], 100 * c[k] / n))
    dec = c['v7.1'] + c['v7.2']
    if dec:
        print('  -> among the %d decided items, v7.2 preferred %.1f%%' % (dec, 100 * c['v7.2'] / dec))

    if emp:
        print('\nPREFERENCE -- one side declined to answer (%d items)' % len(emp))
        c2 = pref(emp)
        n2 = sum(c2.values())
        for k in ('v7.1', 'v7.2', 'equal', 'neither'):
            if c2[k]:
                print('  %-8s %4d  (%.1f%%)' % (k, c2[k], 100 * c2[k] / n2))
        silent = collections.Counter()
        for r in emp:
            k = key[r['item_id']]
            quiet = 'v7.1' if k['v71_empty'] else 'v7.2'
            m = r.get('more_useful')
            chosen = side(r, m) if m in ('A', 'B') else m
            silent[(quiet, chosen == quiet)] += 1
        print('  the silent side was preferred: %d; the answering side: %d'
              % (sum(v for (q, w), v in silent.items() if w),
                 sum(v for (q, w), v in silent.items() if not w)))

    # ---- per-round attribute rates
    print('\nATTRIBUTES -- each round scored on the same pairs')
    print('%-18s %12s %12s' % ('', 'v7.1', 'v7.2'))
    for label, fld in (('states purpose', 'states_purpose'),
                       ('overreaches', 'overreaches'),
                       ('specific to pair', 'specific_to_pair')):
        acc = {'v7.1': [0, 0], 'v7.2': [0, 0]}
        for r in rows:
            for which in ('a', 'b'):
                v = r.get('%s_%s' % (which, fld))
                if v not in ('yes', 'no'):
                    continue
                k = side(r, which.upper())
                # an empty rationale cannot state a purpose or overreach; exclude it
                ke = key[r['item_id']]
                if (k == 'v7.1' and ke['v71_empty']) or (k == 'v7.2' and ke['v72_empty']):
                    continue
                acc[k][1] += 1
                acc[k][0] += (v == 'yes')
        f = []
        for k in ('v7.1', 'v7.2'):
            y, t = acc[k]
            f.append('%4d/%-4d %5.1f%%' % (y, t, 100 * y / t) if t else '      n/a')
        print('%-18s %s %s' % (label, f[0], f[1]))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
