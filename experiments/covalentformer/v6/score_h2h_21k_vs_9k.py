#!/usr/bin/env python3
"""Score the paired head-to-head. Controls first, then per test set, then pooled.

PER TEST SET IS NOT OPTIONAL. Each arm is at home on one of them -- the 21k val carries
cofold-derived pockets and ChEMBL potency pairs, the 9k val crystallographic pockets and PDB
pairs. "A beats B" pooled across both would hide the only interesting possibility: that each
wins at home, which is a statement about transfer rather than about quality.

The forced choice is the headline because it cancels the two confounds that wrecked the earlier
single-slot numbers: verbosity (the corpora's own sentences are 77 vs 33 words, and
teacher-forced loss largely measures that) and sitting-to-sitting reviewer drift.
"""
import argparse
import collections
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--key', required=True)
    a = ap.parse_args()

    K = json.load(open(os.path.expanduser(a.key)))
    key = {k['item_id']: k for k in K['key']}
    subs = {}
    for f in sorted(glob.glob(os.path.join(os.path.expanduser(a.dir), 'returned_*.json'))):
        d = json.load(open(f))
        rv = d.get('reviewer') or os.path.basename(f).split('_')[-1].split('.')[0]
        subs[rv] = {v['item_id']: v for v in d.get('verdicts', []) if v.get('item_id')}
    if not subs:
        raise SystemExit('nothing returned yet in %s' % a.dir)
    print('reviewers: %s' % ', '.join('%s (%d)' % (k, len(v)) for k, v in subs.items()))

    # ---------------- controls ----------------
    print('\nCONTROLS -- read before anything else')
    hit = tot = 0
    for ck, field, bad in (('ctrl_scrambled_reason', 'better_reason', None),
                           ('ctrl_invented_residue', 'better_pocket', None),
                           ('ctrl_decoy_molecule', 'better_smiles', None)):
        ids = [i for i, k in key.items() if k['kind'] == ck]
        line = []
        for rv in sorted(subs):
            ok = 0
            for i in ids:
                v = subs[rv].get(i) or {}
                bad_slot = 'slot_%d' % key[i]['bad_slot']
                good = 'slot_%d' % (3 - key[i]['bad_slot'])
                if v.get(field) == good:
                    ok += 1
            line.append('%d/%d' % (ok, len(ids)))
            hit += ok
            tot += len(ids)
        print('  %-24s %-16s %s' % (ck, field, '  '.join(line)))
    print('  control detection overall: %d/%d = %.0f%%' % (hit, tot, 100 * hit / max(tot, 1)))
    if tot and hit / tot < 0.7:
        print('\n*** CONTROLS FAILED -- the arm comparison below is not reportable ***')

    # ---------------- the forced choice, by test set ----------------
    real = [i for i, k in key.items() if k['kind'] == 'real']
    sets = sorted({key[i]['test_set'] for i in real})

    def winner(i, field):
        """Majority arm across reviewers for one item, or None on a tie."""
        votes = []
        for rv in subs:
            v = (subs[rv].get(i) or {}).get(field)
            if v in ('slot_1', 'slot_2'):
                votes.append(key[i][v])          # slot -> arm
            elif v == 'tie':
                votes.append('tie')
        if not votes:
            return None
        c = collections.Counter(votes).most_common()
        if len(c) > 1 and c[0][1] == c[1][1]:
            return 'tie'
        return c[0][0]

    print('\nFORCED CHOICE -- which arm the reviewers preferred')
    for ts in sets:
        ids = [i for i in real if key[i]['test_set'] == ts]
        print('\n  %s   (n=%d)' % (ts, len(ids)))
        print('    %-16s %10s %10s %7s' % ('question', 'pocket21k', 'pp9k', 'tie'))
        for field, label in (('better_smiles', 'molecule'), ('better_reason', 'reason'),
                             ('better_pocket', 'pocket use'), ('overall', 'OVERALL')):
            c = collections.Counter(winner(i, field) for i in ids)
            print('    %-16s %9d%% %9d%% %6d%%'
                  % (label, 100 * c['pocket21k'] / len(ids), 100 * c['pp9k'] / len(ids),
                     100 * c['tie'] / len(ids)))

    # ---------------- absolute per-slot rates, same sitting ----------------
    print('\nPER-SLOT RATES (same reviewers, same sitting)')
    print('  %-34s %-10s %-10s' % ('', 'pocket21k', 'pp9k'))
    for ts in sets:
        ids = [i for i in real if key[i]['test_set'] == ts]
        print('  %s' % ts)
        for field, want, label in (('smiles_sound', 'yes', 'molecule sound'),
                                   ('reason_sound', 'yes', 'reason sound'),
                                   ('pocket_used', 'yes', 'pocket used, contacts real'),
                                   ('pocket_used', 'invented', 'pocket INVENTED (lower=better)')):
            got = {'pocket21k': [], 'pp9k': []}
            for i in ids:
                for rv in subs:
                    v = subs[rv].get(i) or {}
                    for slot in ('slot_1', 'slot_2'):
                        arm = key[i][slot]
                        val = (v.get(slot) or {}).get(field)
                        if val is not None:
                            got[arm].append(1 if val == want else 0)
            print('    %-32s %8.0f%% %9.0f%%'
                  % (label,
                     100 * sum(got['pocket21k']) / max(len(got['pocket21k']), 1),
                     100 * sum(got['pp9k']) / max(len(got['pp9k']), 1)))


if __name__ == '__main__':
    main()
