#!/usr/bin/env python
"""Is the ZAP70 retrieval test WELL-POSED? Measured before any model generates anything.

THE PROPOSED TEST is: seed the generator with a known ZAP70 binder, and see whether it reaches a
HELD-OUT ZAP70 active. That test only means something if three things are true, and none of them
is true by assumption:

  Q1  Is the target set REACHABLE from the seed at all? If the nearest active to Mol1 sits at
      Tanimoto 0.15, then "reach an active" is asking for a scaffold hop, not an analogue, and a
      hit-to-lead model failing it says nothing about hit-to-lead.
  Q2  What is the ACHIEVABLE ceiling? The internal nearest-neighbour distribution AMONG the actives
      is the right reference: it is what "one active away from another active" actually looks like
      in this series. A threshold above that ceiling cannot be met by any model.
  Q3  Is the seed the same CHEMISTRY as the targets? Mol1 is a covalent acrylamide. If the ChEMBL
      set is non-covalent phosphotyrosine mimetics, the two are different programmes and the test
      is measuring series transfer, not analogue generation.

AND THE FLOOR THAT MATTERS MOST. #231 measured that the CovLLM transfer cohort is 67.8% VERBATIM
COPIES of the input. A copying model inherits the SEED's own score on every retrieval metric. So
the floor for any such metric is not zero and is not a random draw -- it is what the unmodified
seed scores. That number is computed here, per seed, and is the bar any claim must clear.
"""
from __future__ import annotations
import os, sys, csv, json, argparse, random
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog('rdApp.*')

ACRYL = Chem.MolFromSmarts('C=CC(=O)[NX3]')


def fp(m):
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--actives', default='data/zap70/docking_results.csv')
    ap.add_argument('--mol1', default='data/zap70/mol1.smi')
    ap.add_argument('--background', default='data/covrxn_pre/train.jsonl',
                    help='molecules for the RANDOM-DRAW floor')
    ap.add_argument('--n-bg', type=int, default=2000)
    ap.add_argument('--out', default='results/zap70_task_geometry.json')
    a = ap.parse_args()
    random.seed(20260922)

    rows = list(csv.DictReader(open(a.actives)))
    act = []
    for r in rows:
        m = Chem.MolFromSmiles(r['smiles'])
        if m is not None:
            act.append((r['chembl_id'], m, float(r['pIC50_exp'])))
    afps = [fp(m) for _, m, _ in act]
    mol1 = Chem.MolFromSmiles(open(a.mol1).read().split()[0])
    out = {'n_actives': len(act)}

    # Q1 -- reachability of the target set from Mol1
    s = DataStructs.BulkTanimotoSimilarity(fp(mol1), afps)
    top = sorted(range(len(s)), key=lambda i: -s[i])[:5]
    out['mol1_to_actives_top5'] = [{'chembl': act[i][0], 'T': round(s[i], 4),
                                    'pIC50': act[i][2]} for i in top]
    out['mol1_max_T'] = round(max(s), 4)

    # Q2 -- the achievable ceiling: how close ARE two actives to each other
    nn = []
    for i in range(len(afps)):
        t = DataStructs.BulkTanimotoSimilarity(afps[i], afps)
        t[i] = -1.0
        nn.append(max(t))
    nn.sort()
    q = lambda f: nn[min(len(nn) - 1, int(f * len(nn)))]
    out['active_internal_nn'] = {'median': round(q(0.5), 4), 'p25': round(q(0.25), 4),
                                 'p75': round(q(0.75), 4), 'min': round(nn[0], 4),
                                 'frac_ge_0.40': round(sum(x >= 0.40 for x in nn) / len(nn), 4)}

    # Q3 -- same chemistry?
    n_acr = sum(1 for _, m, _ in act if m.HasSubstructMatch(ACRYL))
    out['actives_with_acrylamide'] = {'n': n_acr, 'frac': round(n_acr / len(act), 4)}
    out['mol1_has_acrylamide'] = bool(mol1.HasSubstructMatch(ACRYL))
    m1s = MurckoScaffold.MurckoScaffoldSmiles(mol=mol1)
    scaf = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) for _, m, _ in act]
    out['mol1_murcko'] = m1s
    out['n_distinct_murcko_actives'] = len(set(scaf))
    out['mol1_murcko_in_actives'] = m1s in set(scaf)

    # THE RANDOM-DRAW FLOOR: unrelated covalent molecules scored by the same rule.
    bg = []
    if os.path.exists(a.background):
        for i, l in enumerate(open(a.background)):
            if i > 60000:
                break
            bg.append(json.loads(l)['hit'])
        bg = random.sample(bg, min(a.n_bg, len(bg)))
    bgm = [Chem.MolFromSmiles(x) for x in bg]
    bgm = [m for m in bgm if m is not None]
    hits40 = 0
    best = []
    for m in bgm:
        t = DataStructs.BulkTanimotoSimilarity(fp(m), afps)
        best.append(max(t))
        hits40 += max(t) >= 0.40
    if best:
        best.sort()
        out['random_draw_floor'] = {
            'n': len(best), 'frac_ge_0.40': round(hits40 / len(best), 4),
            'median_max_T': round(best[len(best) // 2], 4), 'p99_max_T': round(best[int(.99 * len(best))], 4)}

    print(json.dumps(out, indent=2))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=2)

    # ---- the verdict, stated in the terms the test will be judged on -------------------------
    print()
    ceil = out['active_internal_nn']['median']
    print('VERDICT')
    print('  achievable ceiling (median active-to-active T)      %.3f' % ceil)
    print('  Mol1 to its nearest ZAP70 active                     %.3f' % out['mol1_max_T'])
    if out['mol1_max_T'] < 0.30:
        print('  -> Mol1 is NOT in the ChEMBL series. "Reach an active from Mol1" is a SCAFFOLD HOP,')
        print('     not analogue generation, and must not be scored as the latter.')
    if out['actives_with_acrylamide']['frac'] < 0.05:
        print('  -> the ChEMBL actives are NON-COVALENT; our models are covalent hit-to-lead.')
        print('     A leave-one-out test INSIDE the actives is the well-posed version.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
