#!/usr/bin/env python
"""OP OBEDIENCE -- the DIRECTED test that change-rate could not answer.

WHAT CHANGE RATE LEFT OPEN. #212 showed the reaction channel moves the emitted molecule 11-14
points more often than a noise-trained control. That is DEPENDENCE: the output responds to the
input. It says nothing about WHERE the molecule moves. The clean-split loss effect is -0.000584,
which suggests the movement is lateral, but loss is an aggregate over tokens and could mask a
real directional effect. This measures direction directly.

THE LABEL. OP is the primary CDL field (P0 = 0.357 over 6 classes, so the majority-class floor is
low enough to be informative; WARHEAD's P0 = 0.890 with a 41-row swap subset is underpowered and
is NOT used here). Each row's OP says what the real analogue did to the hit:
    GROW / LINK_EXTEND  -> analogue is BIGGER than hit
    TRIM / LINK_SHORTEN -> analogue is SMALLER
    REPLACE / NONE      -> no size direction implied; EXCLUDED and COUNTED, not scored as failures
We score the SIGN of heavy-atom delta, which is the part of OP a generator can actually realise
and the only part that survived the entropy audit as non-decoration (heavy_delta_sign: KEEP).

THE NULL IS NOT ZERO AND NOT 0.5. A model that ignores conditioning entirely still gets rows
right at the rate the HIT ITSELF predicts -- regression to the mean makes big hits shrink and
small hits grow. So the floor quoted here is the shufctl arm's own obedience, measured on the
SAME rows from a checkpoint trained on DERANGED conditioning. Quoting against 0.5 would be the
same error that turned two non-directional params into "small positives" earlier in this project.
"""
from __future__ import annotations
import os, sys, json, argparse, collections, math
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

BIGGER = {'GROW', 'LINK_EXTEND'}
SMALLER = {'TRIM', 'LINK_SHORTEN'}


def heavy(s):
    m = Chem.MolFromSmiles(s) if s else None
    return m.GetNumHeavyAtoms() if m is not None else None


def score(path):
    d = json.load(open(path))
    recs = d['records']
    out = collections.Counter()
    per_op = collections.defaultdict(lambda: [0, 0])
    per_prot = collections.defaultdict(lambda: [0, 0])
    for r in recs:
        op = r.get('op')
        if op in BIGGER:
            want = +1
        elif op in SMALLER:
            want = -1
        else:
            out['excluded_no_direction'] += 1
            continue
        h, g = heavy(r['hit']), heavy(r['canon_true'])
        if h is None or g is None:
            out['excluded_unparseable'] += 1
            continue
        if g == h:
            out['excluded_no_change'] += 1      # a no-op cannot obey a direction
            continue
        got = 1 if g > h else -1
        ok = int(got == want)
        out['scored'] += 1; out['correct'] += ok
        per_op[op][0] += ok; per_op[op][1] += 1
        per_prot[r.get('protein')][0] += ok; per_prot[r.get('protein')][1] += 1
    return out, per_op, per_prot


def twoprop(c1, n1, c0, n0):
    if not n1 or not n0:
        return float('nan'), float('nan')
    p1, p0 = c1 / n1, c0 / n0
    pp = (c1 + c0) / (n1 + n0)
    se = math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n0))
    if se == 0:
        return float('nan'), float('nan')
    z = (p1 - p0) / se
    return z, math.erfc(abs(z) / math.sqrt(2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gen', default='results/gen')
    ap.add_argument('--floor', default='shufctl')
    ap.add_argument('--out', default='results/gen/OP_OBEDIENCE.json')
    a = ap.parse_args()

    arms = {}
    for f in sorted(os.listdir(a.gen)):
        if not f.endswith('_test.json'):
            continue
        arms[f[:-len('_test.json')]] = score(os.path.join(a.gen, f))

    fo_, fop, _ = arms[a.floor]
    fc, fn = fo_['correct'], fo_['scored']
    print('OP obedience on the DE-LEAKED test. Direction-bearing OP classes only.')
    print('FLOOR = %s (trained on DERANGED conditioning), same rows, same checkpoint family.\n'
          % a.floor)
    print('%-12s %8s %8s %10s %10s %9s' % ('arm', 'correct', 'scored', 'obedience',
                                           'vs floor', 'p'))
    res = {}
    for k in ('rxn_only', 'full', 'pocket_only', a.floor):
        if k not in arms:
            continue
        o, po, pp = arms[k]
        c, n = o['correct'], o['scored']
        if k == a.floor:
            print('%-12s %8d %8d %9.1f%% %10s %9s' % (k, c, n, 100.0 * c / max(n, 1),
                                                      'FLOOR', '-'))
        else:
            z, p = twoprop(c, n, fc, fn)
            print('%-12s %8d %8d %9.1f%% %+9.1f pt %9.4f%s'
                  % (k, c, n, 100.0 * c / max(n, 1),
                     100.0 * (c / max(n, 1) - fc / max(fn, 1)), p, '  *' if p < 0.05 else ''))
        res[k] = {'correct': c, 'scored': n, 'obedience': c / max(n, 1),
                  'excluded': {kk: vv for kk, vv in o.items()
                               if kk.startswith('excluded')},
                  'per_op': {kk: {'correct': v[0], 'n': v[1]} for kk, v in po.items()}}
    print('\nPER-OP (never pooled across classes):')
    for k in ('rxn_only', 'full', 'pocket_only', a.floor):
        if k not in arms:
            continue
        _, po, _ = arms[k]
        cells = ' '.join('%s %d/%d' % (op, v[0], v[1]) for op, v in sorted(po.items()))
        print('  %-12s %s' % (k, cells))
    print('\nEXCLUSIONS (counted, never charged to the model as failures):')
    for k in ('rxn_only', 'full', 'pocket_only', a.floor):
        if k not in arms:
            continue
        o, _, _ = arms[k]
        print('  %-12s %s' % (k, {kk: vv for kk, vv in o.items()
                                  if kk.startswith('excluded')}))
    json.dump(res, open(a.out, 'w'), indent=2)
    print('\nwrote %s' % a.out)


if __name__ == '__main__':
    main()
