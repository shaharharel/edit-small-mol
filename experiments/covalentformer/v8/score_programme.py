#!/usr/bin/env python3
"""Score proposals for the five unseen covalent programmes against the edit each one actually made.

WHY THIS IS SEPARATE FROM score_bench.py. The benchmark asks "of a paper's many analogues, did the
model land on this row's", and its series and retrieval metrics both lean on the paper's full
analogue set. A programme row has exactly ONE reference -- the edit the programme made -- and no
bag of siblings, so series and per-paper retrieval are undefined here and are not reported. What is
reported is: did any of k samples reproduce the reference exactly, and how close did the nearest
sample get.

THE NULL THAT MATTERS HERE IS ECHOING THE INPUT. These are single-step analogues, so the input and
the reference differ by one edit and are already 0.6-0.9 Tanimoto apart. A model that returns the
input unchanged therefore scores a high Tanimoto while having proposed nothing. Mean Tanimoto is
meaningless without that null beside it, so both are printed and the model is only credited with
the DIFFERENCE. Exact match is the honest headline; it is immune to this.
"""
import argparse, collections, json, sys
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs
RDLogger.DisableLog('rdApp.*')


def canon(s):
    if not s:
        return None
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m else None


def fp(s):
    m = Chem.MolFromSmiles(s) if s else None
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m else None


def tan(a, b):
    fa, fb = fp(a), fp(b)
    return DataStructs.TanimotoSimilarity(fa, fb) if (fa and fb) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gens')
    ap.add_argument('--group', default='programme')
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.gens) if l.strip()]
    by = collections.defaultdict(list)
    for r in rows:
        by[(r.get(a.group), r.get('pair'))].append(r)

    print('%-10s %-18s %5s %6s  %6s  %7s  %7s  %7s' %
          ('programme', 'pair', 'k', 'valid%', 'exact', 'bestTan', 'inputTan', 'gain'))
    print('-' * 88)
    agg = collections.Counter()
    tans, itans, gains = [], [], []
    for (prog, pair), rs in sorted(by.items()):
        ref = canon(rs[0].get('reference_smiles'))
        inp = canon(rs[0].get('input_smiles'))
        gens = [canon(r.get('gen_smiles')) for r in rs]
        ok = [g for g in gens if g]
        hit = any(g == ref for g in ok)
        # the nearest of k samples, and what echoing the input would have scored
        best = max((tan(g, ref) for g in ok), default=0.0)
        it = tan(inp, ref)
        agg['rows'] += 1
        agg['exact'] += int(hit)
        agg['valid'] += len(ok)
        agg['gens'] += len(gens)
        tans.append(best); itans.append(it); gains.append(best - it)
        print('%-10s %-18s %5d %6.1f  %6s  %7.3f  %7.3f  %+7.3f' %
              (str(prog)[:10], str(pair)[:18], len(rs), 100.0 * len(ok) / max(1, len(gens)),
               'YES' if hit else '.', best, it, best - it))
    n = max(1, agg['rows'])
    print('-' * 88)
    print('%d pairs | valid %.1f%% | EXACT %d/%d = %.1f%%' %
          (agg['rows'], 100.0 * agg['valid'] / max(1, agg['gens']), agg['exact'], agg['rows'],
           100.0 * agg['exact'] / n))
    print('best-of-k Tanimoto to reference  %.3f' % (sum(tans) / n))
    print('NULL echo-the-input  Tanimoto    %.3f   <- subtract this; it proposed nothing' %
          (sum(itans) / n))
    print('gain over the null               %+.3f' % (sum(gains) / n))
    if sum(gains) / n <= 0:
        print('   the model is NOT beating the echo null on similarity; only exact match counts.')


if __name__ == '__main__':
    main()
