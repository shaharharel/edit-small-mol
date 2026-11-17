"""INDEPENDENT descriptor-null re-derivation. Read-only on the repo; nothing written back.

Target: extent_delta (the ONE conditioning channel the steer dataset carries).
Claim under test: a single integer -- delta(topological diameter) -- recovers most of it,
INVARIANTLY across harness constructions.

Discipline: lambda is selected on an INNER split whose grouping matches the OUTER split.
Mismatched inner splits have been worth up to 0.60 R2 of self-deception in this project.
"""
import os, sys, json, argparse
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import AllChem, Descriptors, rdmolops
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
RDLogger.DisableLog('rdApp.*')

LAM = np.logspace(-3, 6, 28)


def comps_of(parents, variants):
    """Union-find over the parent<->variant graph -- the SAME rule the builder uses."""
    par = {}
    def find(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for a, b in zip(parents, variants):
        ra, rb = find(a), find(b)
        if ra != rb: par[ra] = rb
    return np.array([find(x) for x in parents])


def topodiam(smi, cache={}):
    if smi in cache: return cache[smi]
    m = Chem.MolFromSmiles(smi)
    v = np.nan
    if m is not None and m.GetNumHeavyAtoms() > 1:
        v = float(rdmolops.GetDistanceMatrix(m).max())
    cache[smi] = v
    return v


def counts(smi, cache={}):
    if smi in cache: return cache[smi]
    m = Chem.MolFromSmiles(smi)
    v = (np.nan, np.nan, np.nan)
    if m is not None:
        v = (float(m.GetNumHeavyAtoms()), float(m.GetNumBonds()), float(Descriptors.NumRotatableBonds(m)))
    cache[smi] = v
    return v


def scaf(smi, cache={}):
    if smi in cache: return cache[smi]
    try:
        m = Chem.MolFromSmiles(smi)
        v = MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m else smi
    except Exception:
        v = smi
    cache[smi] = v
    return v


def fp(smi, nbits, cache={}):
    k = (smi, nbits)
    if k in cache: return cache[k]
    m = Chem.MolFromSmiles(smi)
    a = np.zeros(nbits, dtype=np.float64)
    if m is not None:
        bv = AllChem.GetMorganFingerprintAsBitVect(m, 2, nbits)
        DataStructs.ConvertToNumpyArray(bv, a)
    cache[k] = a
    return a


def r2(y, p):
    ss = ((y - y.mean()) ** 2).sum()
    return 1.0 - ((y - p) ** 2).sum() / ss


def fit_eval(Xtr, ytr, gtr, Xte, yte, nfold_inner=5):
    """Ridge with lambda chosen on an inner GROUPED split matching the outer grouping."""
    ug = np.unique(gtr)
    k = int(min(nfold_inner, len(ug)))
    if k < 2:
        lam = 1.0
    else:
        gkf = GroupKFold(n_splits=k)
        sc = np.zeros(len(LAM))
        for itr, iva in gkf.split(Xtr, ytr, groups=gtr):
            mu, sd = Xtr[itr].mean(0), Xtr[itr].std(0); sd[sd == 0] = 1.0
            A, B = (Xtr[itr] - mu) / sd, (Xtr[iva] - mu) / sd
            for j, l in enumerate(LAM):
                m = Ridge(alpha=l, fit_intercept=True).fit(A, ytr[itr])
                sc[j] += r2(ytr[iva], m.predict(B))
        lam = LAM[int(np.argmax(sc))]
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1.0
    m = Ridge(alpha=lam, fit_intercept=True).fit((Xtr - mu) / sd, ytr)
    return r2(yte, m.predict((Xte - mu) / sd)), float(lam)


def build_features(d, nbits=2048):
    P, V = d.parent.values, d.variant.values
    dtd = np.array([topodiam(b) - topodiam(a) for a, b in zip(P, V)])[:, None]
    ca = np.array([counts(a) for a in P]); cb = np.array([counts(b) for b in V])
    dcnt = cb - ca                                  # heavy, bond, rotB deltas
    sa = np.array([scaf(a) for a in P]); sb = np.array([scaf(b) for b in V])
    sid = (sa == sb).astype(float)[:, None]
    dfp = np.array([fp(b, nbits) - fp(a, nbits) for a, b in zip(P, V)])
    return dict(
        one_int=dtd,
        heavy_bond=dcnt[:, :2],
        heavy_bond_rot=dcnt,
        murcko_id=sid,
        ecfp4_delta=dfp,
        ecfp4_plus_one_int=np.hstack([dfp, dtd]),
        one_int_plus_heavy=np.hstack([dtd, dcnt[:, :1]]),
    )


def run(path, tag, nbits=2048, target='extent_delta'):
    d = pd.read_csv(path)
    d = d[d[target].notna()].reset_index(drop=True)
    y = d[target].values.astype(float)
    if '_comp' in d.columns:
        g_comp = d['_comp'].values
    else:
        g_comp = comps_of(d.parent.values, d.variant.values)
    g_par = d.parent.values
    g_scaf = np.array([scaf(a) for a in d.parent.values])
    F = build_features(d, nbits)

    out = {}
    print('\n===== %s  n=%d  target=%s  (nbits=%d) =====' % (tag, len(d), target, nbits))
    print('  n_comp=%d  n_parent=%d  n_parent_scaffold=%d  y: mean %.4f sd %.4f'
          % (len(set(map(str, g_comp))), len(set(g_par)), len(set(g_scaf)), y.mean(), y.std()))

    # --- CONSTRUCTIONS. Each names its OUTER grouping; the inner lambda split uses the SAME grouping.
    constructions = [
        ('C1_comp_5fold',   g_comp, 5),
        ('C2_comp_10fold',  g_comp, 10),
        ('C3_parent_5fold', g_par,  5),
        ('C4_scaffold_5fold', g_scaf, 5),
    ]
    for cname, groups, nf in constructions:
        ug = np.unique(groups)
        nf = int(min(nf, len(ug)))
        if nf < 2: continue
        gkf = GroupKFold(n_splits=nf)
        res = {k: [] for k in F}
        lams = {k: [] for k in F}
        for itr, ite in gkf.split(np.zeros(len(y)), y, groups=groups):
            for k, X in F.items():
                s, l = fit_eval(X[itr], y[itr], groups[itr], X[ite], y[ite])
                res[k].append(s); lams[k].append(l)
        out[cname] = {k: float(np.mean(v)) for k, v in res.items()}
        print('  -- %s (%d folds)' % (cname, nf))
        for k in F:
            print('     %-22s R2 %+.4f   (fold sd %.4f, lam med %g)'
                  % (k, np.mean(res[k]), np.std(res[k]), np.median(lams[k])))

    # --- C5: the file's OWN shipped split, if present (single holdout)
    if 'split' in d.columns and (d.split == 'valid').any():
        itr = np.where(d.split.values == 'train')[0]; ite = np.where(d.split.values == 'valid')[0]
        row = {}
        print('  -- C5_shipped_split (train %d / valid %d)' % (len(itr), len(ite)))
        for k, X in F.items():
            s, l = fit_eval(X[itr], y[itr], g_comp[itr], X[ite], y[ite])
            row[k] = float(s)
            print('     %-22s R2 %+.4f   (lam %g)' % (k, s, l))
        out['C5_shipped_split'] = row

    # --- MISMATCHED-INNER CONTROL: same outer folds, but lambda picked on a RANDOM inner split.
    # This is the self-deception channel; quantify it rather than assert it.
    gkf = GroupKFold(n_splits=5)
    mm = {k: [] for k in F}
    rng = np.random.default_rng(0)
    for itr, ite in gkf.split(np.zeros(len(y)), y, groups=g_comp):
        fake = rng.integers(0, 5, size=len(itr))    # random groups == random inner split
        for k, X in F.items():
            s, _ = fit_eval(X[itr], y[itr], fake, X[ite], y[ite])
            mm[k].append(s)
    out['C6_MISMATCHED_inner_random'] = {k: float(np.mean(v)) for k, v in mm.items()}
    print('  -- C6_MISMATCHED_inner (random inner split, comp-disjoint outer) [CONTROL]')
    for k in F:
        print('     %-22s R2 %+.4f   (delta vs C1: %+.4f)'
              % (k, np.mean(mm[k]), np.mean(mm[k]) - out['C1_comp_5fold'][k]))

    # --- SHUFFLED-y CONTROL on the one integer + ecfp4
    gkf = GroupKFold(n_splits=5)
    sh = {k: [] for k in ('one_int', 'ecfp4_delta')}
    ys = rng.permutation(y)
    for itr, ite in gkf.split(np.zeros(len(y)), y, groups=g_comp):
        for k in sh:
            s, _ = fit_eval(F[k][itr], ys[itr], g_comp[itr], F[k][ite], ys[ite])
            sh[k].append(s)
    out['C7_shuffled_y'] = {k: float(np.mean(v)) for k, v in sh.items()}
    print('  -- C7_shuffled_y [CONTROL]: ' + '  '.join('%s %+.4f' % (k, np.mean(v)) for k, v in sh.items()))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--path'); ap.add_argument('--tag'); ap.add_argument('--nbits', type=int, default=2048)
    ap.add_argument('--target', default='extent_delta')
    ap.add_argument('--json', default=None)
    a = ap.parse_args()
    o = run(a.path, a.tag, a.nbits, a.target)
    if a.json: json.dump(o, open(a.json, 'w'), indent=1)
