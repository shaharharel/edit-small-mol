"""Empirically test the claim that E1Dev's references are MMP products of the parent.

The claim was made in a write-up, not measured. `e1dev.py` contains no MMP, similarity or
transformation-size requirement, so if the references are MMP-like it is a property of the
underlying data rather than of the panel's construction -- and it may simply be false.

Reports the distribution of parent->reference Tanimoto, heavy-atom delta and MCS coverage,
plus the share that an MMP-style single-point rule would actually admit. Prints the counts
beside every conclusion, since a share without its denominator is a rate without a denominator.
"""
import json
import sys
from collections import Counter

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdFMCS
from rdkit.DataStructs import TanimotoSimilarity

RDLogger.DisableLog('rdApp.*')

PANEL = 'data/covf_v93_panels/matched_core_dev_v1.jsonl'


def fp(m):
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)


def main() -> int:
    rows = [json.loads(l) for l in open(PANEL)]
    pairs, unparseable = [], 0
    for r in rows:
        a = Chem.MolFromSmiles(r.get('parent_smiles') or '')
        b = Chem.MolFromSmiles(r.get('product') or '')
        if a is None or b is None:
            unparseable += 1
            continue
        pairs.append((r, a, b))

    print('panel rows %d | parseable pairs %d | unparseable %d' % (len(rows), len(pairs), unparseable))
    if not pairs:
        print('NO PARSEABLE PAIRS -- nothing measured, not a zero')
        return 1

    tan, dh, mcsfrac = [], [], []
    for _, a, b in pairs:
        tan.append(TanimotoSimilarity(fp(a), fp(b)))
        dh.append(abs(a.GetNumHeavyAtoms() - b.GetNumHeavyAtoms()))
        res = rdFMCS.FindMCS([a, b], timeout=5, ringMatchesRingOnly=True, completeRingsOnly=False)
        if res.canceled or res.numAtoms == 0:
            mcsfrac.append(None)
        else:
            mcsfrac.append(res.numAtoms / max(a.GetNumHeavyAtoms(), b.GetNumHeavyAtoms()))

    def pct(vals, q):
        s = sorted(v for v in vals if v is not None)
        return s[min(len(s) - 1, int(q * len(s)))] if s else float('nan')

    print('\nparent->reference Tanimoto (Morgan r2 2048)')
    print('  n %d  min %.3f  p10 %.3f  median %.3f  p90 %.3f  max %.3f'
          % (len(tan), min(tan), pct(tan, .10), pct(tan, .50), pct(tan, .90), max(tan)))
    print('heavy-atom delta |dHA|')
    print('  n %d  median %d  p90 %d  max %d' % (len(dh), pct(dh, .50), pct(dh, .90), max(dh)))
    ok = [m for m in mcsfrac if m is not None]
    print('MCS coverage of the larger molecule')
    print('  n %d (timed out/empty %d)  median %.3f  p10 %.3f'
          % (len(ok), len(mcsfrac) - len(ok), pct(ok, .50), pct(ok, .10)))

    # An MMP-style single-point rule, stated explicitly rather than implied.
    strict = sum(1 for t, d in zip(tan, dh) if t >= 0.6 and d <= 8)
    loose = sum(1 for t, d in zip(tan, dh) if t >= 0.4 and d <= 13)
    identical = sum(1 for t in tan if t >= 0.999)
    print('\nwould an MMP-style rule admit these references?')
    print('  Tanimoto>=0.6 AND |dHA|<=8   %4d of %d = %.1f%%' % (strict, len(tan), 100 * strict / len(tan)))
    print('  Tanimoto>=0.4 AND |dHA|<=13  %4d of %d = %.1f%%' % (loose, len(tan), 100 * loose / len(tan)))
    print('  fingerprint-identical        %4d of %d = %.1f%%' % (identical, len(tan), 100 * identical / len(tan)))
    far = sum(1 for t in tan if t < 0.4)
    print('  Tanimoto<0.4 (NOT MMP-like)  %4d of %d = %.1f%%' % (far, len(tan), 100 * far / len(tan)))

    print('\nreference multiplicity per (paper,parent)')
    c = Counter((r.get('paper_id'), r.get('parent_smiles')) for r, _, _ in pairs)
    mult = Counter(c.values())
    print('  distinct (paper,parent): %d | refs/parent median %d max %d'
          % (len(c), pct(list(c.values()), .50), max(c.values())))
    print('  distribution: %s' % dict(sorted(mult.items())[:10]))
    return 0


if __name__ == '__main__':
    sys.exit(main())
