"""Reconcile the reported parent-reference Tanimoto medians: 0.649, 0.726 and 0.914.

Three numbers, three choices. A median over all references is not a median of per-query maxima,
and the 584-row panel is not the 295-reference scoring set. This states the fingerprint, the
canonicalization and the reference membership explicitly, then reports every combination, so the
reader sees which choice yields which number instead of trusting one.

Fingerprint: Morgan, radius 2, 2048 bits, BIT vector (not counts), default invariants, chirality
not included. Canonicalization: MolFromSmiles -> MolToSmiles, RDKit defaults.
Reference membership: the 295 `direct` entries of E1Dev_scoring_only.json over 46 queries; the
parent is joined from matched_core_dev_v1.jsonl through `pair_uids`.
"""
import json
import statistics as st
import sys

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.DataStructs import TanimotoSimilarity

RDLogger.DisableLog('rdApp.*')

SCORING = 'data/e1dev_panel/as_delivered/E1Dev_scoring_only.json'
PANEL = 'data/covf_v93_panels/matched_core_dev_v1.jsonl'


def mol(s):
    return Chem.MolFromSmiles(s or '')


def fp(m):
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)


def scaf(m):
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:
        return None


def med(v):
    return st.median(v) if v else float('nan')


def main():
    panel = {r['pair_uid']: r for r in (json.loads(l) for l in open(PANEL))}
    d = json.load(open(SCORING))

    per_query, unresolved, unparseable = {}, 0, 0
    for qid, q in d.items():
        uids = q.get('pair_uids') or []
        refs = q.get('direct') or []
        parents = {panel[u]['parent_smiles'] for u in uids if u in panel}
        unresolved += sum(1 for u in uids if u not in panel)
        if len(parents) != 1:
            # Stated, never silently collapsed: a query with several parents is not one comparison.
            print('  NOTE %s has %d distinct parents across its pair_uids' % (qid, len(parents)))
        pm = mol(sorted(parents)[0]) if parents else None
        if pm is None:
            continue
        pfp, psc = fp(pm), scaf(pm)
        rec = []
        for r in refs:
            rm = mol(r)
            if rm is None:
                unparseable += 1
                continue
            rec.append({
                'tan': TanimotoSimilarity(pfp, fp(rm)),
                'same_scaffold': scaf(rm) == psc,
                'dHA': abs(pm.GetNumHeavyAtoms() - rm.GetNumHeavyAtoms()),
            })
        if rec:
            per_query[qid] = rec

    flat = [r['tan'] for v in per_query.values() for r in v]
    closest = [max(r['tan'] for r in v) for v in per_query.values()]
    print('\nreference membership: %d queries, %d references (unresolved uids %d, unparseable %d)'
          % (len(per_query), len(flat), unresolved, unparseable))

    print('\nSAME DATA, DIFFERENT AGGREGATION')
    print('  median over ALL %d references        %.4f' % (len(flat), med(flat)))
    print('  median of PER-QUERY CLOSEST (max)    %.4f' % med(closest))
    print('  mean   of per-query MEDIAN           %.4f'
          % med([med([r['tan'] for r in v]) for v in per_query.values()]))

    sims = []
    for r in panel.values():
        a, b = mol(r.get('parent_smiles')), mol(r.get('product'))
        if a is not None and b is not None:
            sims.append(TanimotoSimilarity(fp(a), fp(b)))
    print('\nDIFFERENT POPULATION')
    print('  median over all %d PANEL rows        %.4f' % (len(sims), med(sims)))

    # Query-level composition: a closest-reference rule cannot see a mixed query.
    comp = {'all_preserving': 0, 'mixed': 0, 'all_changing': 0}
    for v in per_query.values():
        n = sum(1 for r in v if r['same_scaffold'])
        comp['all_preserving' if n == len(v) else ('all_changing' if n == 0 else 'mixed')] += 1
    print('\nQUERY-LEVEL SCAFFOLD COMPOSITION (invisible to a closest-reference rule)')
    for k, n in comp.items():
        print('  %-16s %d of %d' % (k, n, len(per_query)))
    ref_same = sum(1 for v in per_query.values() for r in v if r['same_scaffold'])
    print('  REFERENCE-level same-scaffold share   %d of %d = %.1f%%'
          % (ref_same, len(flat), 100 * ref_same / len(flat)))
    print('\nfingerprint: Morgan r=2, 2048 BIT, default invariants, no chirality')
    print('canonicalization: MolFromSmiles -> MolToSmiles, RDKit defaults')
    print('parent join: matched_core_dev_v1.jsonl via pair_uids')
    return 0


if __name__ == '__main__':
    sys.exit(main())
