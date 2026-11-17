#!/usr/bin/env python
"""A novelty control for ZAP70 retrieval that CAN FAIL -- unlike the one it replaces.

WHY THIS EXISTS. The memorisation control I ran first asked "is the retrieved active present in
the training corpus?" and got 0/171 for CovRXN and 0/11 for CovLLM. That is a real answer to the
"retrieval is just recall" confound, but it is a STRUCTURAL GUARANTEE, not a measurement: 0 of
the 280 ZAP70 actives appear anywhere in the 1,441-molecule corpus, so no generation could POSSIBLY
have been a memorised active. A control whose outcome is fixed before the model runs cannot
support a claim about the model. I demoted it for that reason and this file is the replacement.

THE TEST. Exact membership is the wrong resolution. A model that has memorised covalent chemistry
does not need to emit a training molecule verbatim -- it can emit something one methyl away from
one, and the ZAP70 actives it happens to land on would then be the ones that sit CLOSEST to the
corpus. So the quantity is graded, not binary:

    for each RETRIEVED active h :  s(h) = max Tanimoto( h , any corpus molecule )

and the comparison is against the population h was drawn from -- the 280 actives themselves, each
with its own corpus-NN similarity. If retrieval is corpus-driven, retrieved actives are drawn
preferentially from the high-s tail and mean s(retrieved) > mean s(all actives). If retrieval is
not corpus-driven, the two distributions coincide. THIS CAN COME OUT EITHER WAY.

THE NULL IS EXACT, not asymptotic. Under H0 the retrieved set is a uniform random subset of the
actives, so the p-value is a permutation test: draw many same-size subsets of the actives, count
how often the subset mean equals or exceeds the observed one. No distributional assumption, and
it stays valid at the n=2 hit counts the CovLLM arms produce -- where it will simply be
underpowered, which the output says out loud rather than hiding behind a p-value.
"""
from __future__ import annotations
import os, sys, json, csv, glob, argparse, random
import numpy as np

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog('rdApp.*')

_GEN = AllChem.GetMorganGenerator(radius=2, fpSize=2048)


def canon(s):
    m = Chem.MolFromSmiles(s) if s else None
    return Chem.MolToSmiles(m) if m is not None else None


def fp(s):
    m = Chem.MolFromSmiles(s) if s else None
    return _GEN.GetFingerprint(m) if m is not None else None


def corpus_nn(smiles_list, corpus_fps):
    """max Tanimoto to ANY corpus molecule, per input molecule."""
    out = []
    for s in smiles_list:
        f = fp(s)
        out.append(max(DataStructs.BulkTanimotoSimilarity(f, corpus_fps)) if f else None)
    return out


def perm_p(observed_mean, pool_vals, k, n_perm, rng):
    """Exact-in-the-limit permutation p: P(mean of a random size-k subset >= observed)."""
    if k == 0:
        return None
    ge = 0
    for _ in range(n_perm):
        if np.mean(rng.sample(pool_vals, k)) >= observed_mean - 1e-12:
            ge += 1
    return (ge + 1) / (n_perm + 1)          # add-one keeps p strictly positive


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--glob', default='results/zap70/*.json',
                    help='cohorts to test; _loo_ summaries are skipped automatically')
    ap.add_argument('--actives', default='data/zap70/docking_results.csv')
    ap.add_argument('--corpus', default='data/covrxn_clean2/train.jsonl')
    ap.add_argument('--n-perm', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=20260922)
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    rng = random.Random(a.seed)

    for p in (a.actives, a.corpus):
        if not os.path.exists(p):
            sys.exit('FATAL: %r not found. This control compares against the SAME corpus every '
                     'other arm is scored on; it cannot be run without it.' % p)

    corpus = set()
    for l in open(a.corpus):
        r = json.loads(l)
        for k in ('hit', 'analogue'):
            c = canon(r[k])
            if c:
                corpus.add(c)
    cfps = [f for f in (fp(c) for c in sorted(corpus)) if f]
    print('corpus: %d unique molecules (%d fingerprinted)' % (len(corpus), len(cfps)))

    acts = []
    for r in csv.DictReader(open(a.actives)):
        c = canon(r['smiles'])
        if c:
            acts.append(c)
    acts = list(dict.fromkeys(acts))
    aset = set(acts)
    s_all = corpus_nn(acts, cfps)
    pool = [x for x in s_all if x is not None]
    s_of = {c: s for c, s in zip(acts, s_all) if s is not None}
    print('actives: %d | corpus-NN Tanimoto  mean %.4f  median %.4f  p90 %.4f  max %.4f'
          % (len(acts), float(np.mean(pool)), float(np.median(pool)),
             float(np.percentile(pool, 90)), float(np.max(pool))))
    print('\nH0: retrieved actives are a UNIFORM random subset of the actives.')
    print('H1: retrieval is corpus-driven -> retrieved actives sit CLOSER to the corpus.\n')
    print('%-24s %5s %10s %10s %9s' % ('arm', 'hits', 'mean_s(hit)', 'mean_s(all)', 'perm_p'))

    out = {}
    for f in sorted(glob.glob(a.glob)):
        if '_loo_' in f:
            continue
        try:
            d = json.load(open(f))
        except Exception:
            continue
        recs = d.get('records') or []
        if not recs:
            continue
        hits = []
        for r in recs:
            seed = canon(r.get('input') or r.get('hit'))
            gens = r.get('canon_k')
            if gens is None:                       # LLM cohorts store raw text
                gens = []
                for g in (r.get('gen_smiles_k') or []):
                    if not g:
                        continue
                    t = g.split('Analogue:')[-1].strip() if 'Analogue:' in g else g
                    gens.append(canon(t))
            for c in gens:
                if c and c in aset and c != seed:
                    hits.append(c)
        vals = [s_of[h] for h in hits if h in s_of]
        nm = os.path.basename(f)[:-5]
        if not vals:
            print('%-24s %5d %10s %10s %9s   (no hits -- untestable)' % (nm, 0, '-', '-', '-'))
            continue
        obs = float(np.mean(vals))
        p = perm_p(obs, pool, len(vals), a.n_perm, rng)
        flag = ''
        if len(vals) < 10:
            flag = '  UNDERPOWERED (n<10)'
        elif p is not None and p < 0.05:
            flag = '  *** CORPUS-DRIVEN'
        print('%-24s %5d %10.4f %10.4f %9.4f%s'
              % (nm, len(vals), obs, float(np.mean(pool)), p, flag))
        out[nm] = {'n_hits': len(vals), 'mean_s_hits': obs,
                   'mean_s_actives': float(np.mean(pool)), 'perm_p': p}

    print('\nREAD: a SMALL p means retrieved actives are closer to the training corpus than a')
    print('random active is -- i.e. retrieval is riding on corpus similarity. A large p means')
    print('the retrieved set is indistinguishable from a random draw of the actives, which is')
    print('what a genuinely non-memorising model looks like. Unlike exact membership, BOTH')
    print('outcomes were reachable before the models ran.')
    if a.out:
        json.dump(out, open(a.out, 'w'), indent=1)
        print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
