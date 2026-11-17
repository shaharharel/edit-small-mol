#!/usr/bin/env python
"""Recover the 147 rows/arm that OP obedience discards, on EXISTING generations. No GPU.

WHY. #213's directed test scores only the size-bearing OP classes (GROW/LINK_EXTEND bigger,
TRIM/LINK_SHORTEN smaller) and EXCLUDES REPLACE and NONE as carrying no direction -- 147 rows
per arm. With ~120 scorable rows left, its MDE at 80% power is 16.3 pts, so it is an honest null
only for large effects. That exclusion is the binding constraint, and REPLACE/NONE are not
actually directionless: they predict something about SIZE, just not its sign.

THE RULES, FIXED BEFORE LOOKING AT ANY RESULT, ONE PER CLASS, NO VARIANTS TRIED:
    NONE     obeyed iff the generated analogue has the SAME heavy-atom count as the hit.
    REPLACE  obeyed iff |delta heavy| <= 2 AND the molecule DIFFERS from the hit.
             (a replacement swaps a group: size roughly preserved, identity changed. Copying the
              hit is not a replacement, and neither is a wholesale size change.)
These are stated here, in the file, before execution. The garden-of-forking-paths risk on a
post-hoc metric is real; the mitigation is one definition, one run, and shufctl as the floor so
every number is a CONTRAST against a model trained on deranged conditioning rather than an
absolute that could be talked up.

THE FLOOR IS NOT 0.5 AND NOT 1/6. It is the shufctl arm's own rate on the same rows. A model
that ignores conditioning still preserves heavy count often, because the prior copies structure.
"""
from __future__ import annotations
import os, json, math, argparse, collections
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')


def canon(s):
    m = Chem.MolFromSmiles(s) if s else None
    return Chem.MolToSmiles(m) if m is not None else None


def heavy(s):
    m = Chem.MolFromSmiles(s) if s else None
    return m.GetNumHeavyAtoms() if m is not None else None


def score(path):
    recs = json.load(open(path))['records']
    per = collections.defaultdict(lambda: [0, 0])
    exc = collections.Counter()
    for r in recs:
        op = r.get('op')
        if op not in ('NONE', 'REPLACE'):
            continue
        h, g = heavy(r['hit']), heavy(r['canon_true'])
        if h is None or g is None:
            exc['unparseable'] += 1
            continue
        same_mol = (r['canon_true'] == canon(r['hit']))
        if op == 'NONE':
            ok = int(g == h)
        else:
            ok = int(abs(g - h) <= 2 and not same_mol)
        per[op][0] += ok
        per[op][1] += 1
    return per, exc


def twoprop(c1, n1, c0, n0):
    if not n1 or not n0:
        return float('nan')
    p1, p0 = c1 / n1, c0 / n0
    pp = (c1 + c0) / (n1 + n0)
    se = math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n0))
    if se == 0:
        return float('nan')
    return math.erfc(abs((p1 - p0) / se) / math.sqrt(2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gen', default='results/gen2')
    ap.add_argument('--floor', default='shufctl')
    ap.add_argument('--out', default='results/gen2/OP_NONSIZE.json')
    a = ap.parse_args()

    arms = {}
    for f in sorted(os.listdir(a.gen)):
        if f.endswith('_test.json'):
            arms[f[:-len('_test.json')]] = score(os.path.join(a.gen, f))
    fper, _ = arms[a.floor]
    print('RECOVERED CLASSES on the de-leaked test. Floor = %s (trained on deranged '
          'conditioning).\n' % a.floor)
    out = {}
    for op in ('REPLACE', 'NONE'):
        fc, fn = fper[op]
        print('  %s  (floor %d/%d = %.1f%%)' % (op, fc, fn, 100.0 * fc / max(fn, 1)))
        out[op] = {}
        for arm in ('full', 'rxn_only', 'pocket_only', a.floor):
            per, _ = arms[arm]
            c, n = per[op]
            if arm == a.floor:
                print('    %-12s %3d/%3d = %5.1f%%   FLOOR' % (arm, c, n, 100.0 * c / max(n, 1)))
            else:
                p = twoprop(c, n, fc, fn)
                print('    %-12s %3d/%3d = %5.1f%%   %+5.1f pt  p=%.4f%s'
                      % (arm, c, n, 100.0 * c / max(n, 1),
                         100.0 * (c / max(n, 1) - fc / max(fn, 1)), p,
                         '  *' if p < 0.05 else ''))
            out[op][arm] = {'correct': c, 'n': n, 'rate': c / max(n, 1)}
        print()
    json.dump(out, open(a.out, 'w'), indent=2)
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()
