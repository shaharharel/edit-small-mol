#!/usr/bin/env python3
"""How high can ZAP70 (CHEMBL2803) absolute pIC50 go WITHOUT label leakage?

    python experiments/run_zap70_honest_ceiling.py --phase A      # representation sweep
    python experiments/run_zap70_honest_ceiling.py --phase B      # model sweep on best reps
    python experiments/run_zap70_honest_ceiling.py --phase C      # kinase pretraining / pooling
    python experiments/run_zap70_honest_ceiling.py --phase D      # ensembles
    python experiments/run_zap70_honest_ceiling.py --phase ABCD

WHY. `results/paper_evaluation/zap70_film_anchor_absolute_10fold.json` claims MAE 0.4694 +- 0.056,
Spearman 0.7994, R2 0.6168 over 280 molecules. `experiments/run_zap70_anchor_reproduce.py` showed
that number needs pairs with ONE leg in the test fold -- those pairs carry the test molecule's own
`value_a`/`value_b` into delta training, and the anchor estimator mean_i(y_i + pred_delta(i->j))
reads it straight back out. Honest rebuild: 0.7233. The open question that audit did NOT settle is
whether Spearman ~0.80 is reachable at all by an honest estimator, since only one estimator family
was tried. This script asks that directly.

PROTOCOL, FIXED FOR EVERY ARM.
  * Molecule-disjoint folds. `folds_by_molecule` shuffles molecule indices with a seed and takes
    every k-th as a test fold, so a molecule appears in exactly one test fold and its label is never
    in any training set of the fold that scores it. Nothing is pair-derived, so the one-leg channel
    that broke the anchor method cannot exist here: the unit of both splitting and prediction is the
    molecule.
  * 10 folds x 5 seeds. At n~257 a fold holds ~26 molecules; a single seed's fold-mean Spearman
    moves by >0.05 on reshuffle, so per-seed means and their min-max are reported and a single-seed
    0.80 is not treated as a result.
  * TRIVIAL FLOOR IS AN ARM. `trivial (train mean)` runs in every table. An arm above that line is
    not predicting anything.
  * Two Spearman estimators are reported because they answer different questions and the published
    claim used the first: `spearman_fold` averages the per-fold statistic over 50 folds of ~26
    molecules; `spearman_oof` ranks the full out-of-fold vector (257 or 280 molecules) once per seed
    and averages over the 5 seeds. The second is the lower-variance estimate of the same quantity
    and is not inflated -- every prediction in it was made by a model that never saw that
    molecule's label -- but it is computed over a wider label range, so it reads slightly higher.
    Both are honest; they are not interchangeable with each other.

LABEL SETS. The audit's residual-gap hypothesis was that the 280-molecule assay-averaged labels are
less noisy than the 257 pair-derived ones. They are not: ZAP70 has 305 measurements for 280
molecules (17 molecules with a replicate, mean within-molecule sd 0.136), and on the 257 shared
molecules the two label definitions differ by a mean absolute 0.0056 with r=0.998. Both are run
anyway so the claim is measured rather than argued, and `ic50_only` drops the 22 Ki rows.

WHAT IT FOUND (results/paper_evaluation/zap70_honest_ceiling.json; 10 folds, 10 seeds, n=257).

  arm                                  MAE     seed rng      R2_f   Spr_f   Spr_oof
  krr / multikernel_mixed_10        0.4450  [.429,.455]     0.651   0.814    0.824
  krr_tanimoto / morgan_r3_4096c    0.4499  [.429,.468]     0.647   0.809    0.818
  xgb / atompair (best non-kernel)  0.4839  [.471,.493]     0.630   0.801    0.811
  ridge / morgan (prior honest best) 0.5010 [.487,.514]     0.571   0.760    0.781
  trivial (train mean)              0.8955  [.893,.900]    -0.038     --       --
  -- the 0.4694 / 0.7994 / 0.6168 claim is cleared on all three metrics, honestly.

The result is a MODEL-FAMILY finding, not one lucky cell: of the 30 kernel cells in phase E,
30/30 beat the claim's MAE and R2 and 27/30 beat its Spearman as well, with the median cell at
0.4534 / 0.8063 / 0.6431. What matters is the kernel, not the fingerprint -- a Tanimoto or MinMax
kernel over COUNT fingerprints beats the same fingerprint under Ridge by ~0.055 MAE, and beats
gradient boosting by ~0.035. Radius, bit width and binary-vs-count move it by <0.01.

Kinase transfer does not help here (phase C). A Ridge fit on the 3,305-row 6-kinase pool and asked
about ZAP70 scores Spearman -0.05 -- no transferable rank signal at all -- so pretraining an MLP
body on it leaves the MLP where it was (0.6845 -> 0.6881, slightly worse), pooling the kinase rows
into the Ridge fit costs 0.055 MAE, and the pool prediction as an extra feature changes nothing.

The number is a same-series number (phase F). 82% of ZAP70 molecules have a training neighbour at
Tanimoto > 0.8, and that bin carries MAE 0.42 against 0.5-0.7 for everything less similar. Under a
Murcko-scaffold-disjoint split the same kernel gives MAE 0.5515, R2_fold 0.279, Spearman_fold 0.641.
Both rows are honest; they measure different questions, and the random-split row is the one
comparable with the published claim.

THE FROZEN LLM EMBEDDING IS REDUNDANT, NOT INFORMATIVE-AND-COMPLEMENTARY (phase G). The project
claim rested on Ridge reading morgan 0.5045 -> morgan+g7 0.4821. Two findings retire it.
  * The g7 state is NOT noise. A ChemDFM RBF kernel alone gives MAE 0.4787 against a 0.8960 floor,
    beating Morgan under Ridge (0.4977), and every blend beats its own row-shuffled control by
    0.015-0.060 MAE. The representation really does know something about these molecules.
  * It adds nothing on top of a fingerprint kernel that is done properly. fp_multikernel_10 alone is
    0.4450; adding g7 at any weight is worse, 0/10 seeds, and the loss is monotone in the weight
    (w=0.02 -0.0022, 0.05 -0.0057, 1/11 -0.0082, 0.20 -0.0129, 0.35 -0.0167), so the optimum weight
    is zero. The same holds on the scaffold-disjoint split, where a pretrained representation had the
    best chance to show itself: 0.5462 -> 0.5462 at w=0.02 (dMAE +0.0000, 6/10 seeds) and worse
    everywhere above. Even inside Ridge the gain is a fingerprint artifact: swap Morgan 2048-bit
    binary for 4096-bit counts and morgan -> morgan+g7 falls to +0.0054 +- 0.0101, 7/10 seeds, i.e.
    within seed noise.
  Read the raw-cosine arm before concluding anything from a blend: g7's raw cosine off-diagonals
  average 0.906, so an uncentred g7 kernel is nearly constant and loses for reasons unrelated to
  chemistry (0.5200 alone, vs 0.4787 for the centred RBF).
"""
import argparse
import json
import os
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
os.environ.setdefault('OMP_NUM_THREADS', '4')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'overlapping_assays', 'molecule_pIC50_minimal.csv')
PAIRS = os.path.join(ROOT, 'data', 'affinity_bench', 'zap70_pairs.csv')
KINASE = os.path.join(ROOT, 'data', 'kinase_within_pairs.csv')
CACHE = os.path.join(ROOT, 'data', 'embedding_cache')
OUT = os.path.join(ROOT, 'results', 'paper_evaluation', 'zap70_honest_ceiling.json')
ZAP70 = 'CHEMBL2803'
N_FOLDS = 10
SEEDS = (0, 1, 2, 3, 4)


# ----------------------------------------------------------------- labels

def labels(which):
    """ZAP70 molecule-level absolute labels. Returns (smiles list, y array, provenance str)."""
    if which == 'pair_median_257':
        d = pd.read_csv(PAIRS)
        a = d[['mol_a', 'value_a']].rename(columns={'mol_a': 'smiles', 'value_a': 'y'})
        b = d[['mol_b', 'value_b']].rename(columns={'mol_b': 'smiles', 'value_b': 'y'})
        g = pd.concat([a, b], ignore_index=True).dropna(subset=['y'])
        g = g.groupby('smiles', as_index=False)['y'].median()
        return g.smiles.tolist(), g.y.values.astype(np.float64), 'median over pair legs'
    raw = pd.read_csv(RAW)
    z = raw[raw.target_chembl_id == ZAP70]
    if which == 'ic50_only':
        z = z[z.standard_type == 'IC50']
    g = z.groupby('molecule_chembl_id').agg(smiles=('smiles', 'first'),
                                            y=('pIC50', 'mean')).reset_index()
    return g.smiles.tolist(), g.y.values.astype(np.float64), 'mean over assay rows'


# ----------------------------------------------------------------- features

def _mols(smiles):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    ms = [Chem.MolFromSmiles(s) for s in smiles]
    assert all(m is not None for m in ms), 'unparseable SMILES'
    return ms


def _morgan(ms, radius, bits, counts=False, feat=False):
    from rdkit.Chem import rdFingerprintGenerator as rfg
    inv = rfg.GetMorganFeatureAtomInvGen() if feat else None
    gen = rfg.GetMorganGenerator(radius=radius, fpSize=bits, atomInvariantsGenerator=inv)
    f = gen.GetCountFingerprintAsNumPy if counts else gen.GetFingerprintAsNumPy
    return np.stack([f(m) for m in ms]).astype(np.float64)


def _descriptors(ms):
    """All RDKit 2D descriptors, non-finite -> 0 and clipped (Ipc overflows float64 otherwise)."""
    from rdkit.Chem import Descriptors
    rows = [list(Descriptors.CalcMolDescriptors(m).values()) for m in ms]
    x = np.asarray(rows, dtype=np.float64)
    x[~np.isfinite(x)] = 0.0
    return np.clip(x, -1e6, 1e6)


def _cached(smiles, name):
    """SMILES-keyed embedding from data/embedding_cache; missing rows raise."""
    d = np.load(os.path.join(CACHE, name), allow_pickle=True)
    idx = {s: i for i, s in enumerate(d['smiles'].tolist())}
    e = d['embeddings']
    miss = [s for s in smiles if s not in idx]
    assert not miss, '%s missing %d of %d molecules' % (name, len(miss), len(smiles))
    return np.stack([e[idx[s]] for s in smiles]).astype(np.float64)


def _docking(smiles):
    """Vina scores (4) + interaction fingerprint (17) on 4K2R. Missing molecules -> NaN column flag.

    277 of 280 molecules are docked. A molecule with no pose gets zeros plus a 1 in a `missing`
    indicator column, so the arm neither drops molecules (which would make its MAE incomparable
    with every other arm's) nor silently imputes a plausible score.
    """
    vs = np.load(os.path.join(CACHE, 'docking_vina_scores.npz'), allow_pickle=True)
    ip = np.load(os.path.join(CACHE, 'docking_interaction_fps.npz'), allow_pickle=True)
    v0 = np.asarray(vs[vs.files[0]]).ravel().shape[0]
    i0 = np.asarray(ip[ip.files[0]]).ravel().shape[0]
    out = np.zeros((len(smiles), v0 + i0 + 1), dtype=np.float64)
    for i, s in enumerate(smiles):
        if s in vs.files and s in ip.files:
            out[i, :v0] = np.asarray(vs[s]).ravel()
            out[i, v0:v0 + i0] = np.asarray(ip[s]).ravel()
        else:
            out[i, -1] = 1.0
    return out


def build_features(smiles, want):
    """name -> matrix. Only the requested names are computed (descriptors cost ~1s/100 mols)."""
    ms = _mols(smiles)
    base = {}

    def need(*names):
        return any(n in want for n in names)

    if need('morgan', 'morgan+desc', 'morgan+maccs+desc', 'kitchen_sink',
            'morgan+chemberta', 'morgan+molformer', 'morgan+unimol', 'morgan+dock',
            'morgan+desc+dock', 'morgan+fmorgan+desc', 'morgan+all_pretrained'):
        base['morgan'] = _morgan(ms, 2, 2048)
    if need('morgan_counts'):
        base['morgan_counts'] = _morgan(ms, 2, 2048, counts=True)
    if need('morgan_r3'):
        base['morgan_r3'] = _morgan(ms, 3, 2048)
    if need('morgan_r3_4096c'):
        base['morgan_r3_4096c'] = _morgan(ms, 3, 4096, counts=True)
    if need('morgan_r1'):
        base['morgan_r1'] = _morgan(ms, 1, 2048)
    if need('fmorgan', 'morgan+fmorgan+desc', 'kitchen_sink'):
        base['fmorgan'] = _morgan(ms, 2, 2048, feat=True)
    if need('rdkit_fp'):
        from rdkit.Chem import rdFingerprintGenerator as rfg
        g = rfg.GetRDKitFPGenerator(fpSize=2048)
        base['rdkit_fp'] = np.stack([g.GetFingerprintAsNumPy(m) for m in ms]).astype(np.float64)
    if need('atompair'):
        from rdkit.Chem import rdFingerprintGenerator as rfg
        g = rfg.GetAtomPairGenerator(fpSize=2048)
        base['atompair'] = np.stack([g.GetCountFingerprintAsNumPy(m) for m in ms]).astype(np.float64)
    if need('maccs', 'morgan+maccs+desc', 'kitchen_sink'):
        from rdkit.Chem import MACCSkeys
        base['maccs'] = np.stack([np.asarray(MACCSkeys.GenMACCSKeys(m)) for m in ms]).astype(np.float64)
    if need('desc', 'morgan+desc', 'morgan+maccs+desc', 'kitchen_sink',
            'morgan+fmorgan+desc', 'morgan+desc+dock', 'desc+dock'):
        base['desc'] = _descriptors(ms)
    if need('chemberta', 'morgan+chemberta', 'kitchen_sink', 'morgan+all_pretrained'):
        base['chemberta'] = _cached(smiles, 'chemberta2-mtr.npz')
    if need('molformer', 'morgan+molformer', 'kitchen_sink', 'morgan+all_pretrained'):
        base['molformer'] = _cached(smiles, 'molformer-xl.npz')
    if need('unimol', 'morgan+unimol', 'kitchen_sink', 'morgan+all_pretrained'):
        base['unimol'] = _cached(smiles, 'unimol-v1.npz')
    if need('dock', 'morgan+dock', 'morgan+desc+dock', 'desc+dock', 'kitchen_sink'):
        base['dock'] = _docking(smiles)

    combos = {
        'morgan+desc': ('morgan', 'desc'),
        'morgan+maccs+desc': ('morgan', 'maccs', 'desc'),
        'morgan+fmorgan+desc': ('morgan', 'fmorgan', 'desc'),
        'morgan+chemberta': ('morgan', 'chemberta'),
        'morgan+molformer': ('morgan', 'molformer'),
        'morgan+unimol': ('morgan', 'unimol'),
        'morgan+all_pretrained': ('morgan', 'chemberta', 'molformer', 'unimol'),
        'morgan+dock': ('morgan', 'dock'),
        'desc+dock': ('desc', 'dock'),
        'morgan+desc+dock': ('morgan', 'desc', 'dock'),
        'kitchen_sink': ('morgan', 'fmorgan', 'maccs', 'desc', 'chemberta', 'molformer',
                         'unimol', 'dock'),
    }
    out = {}
    for n in want:
        if n in base:
            out[n] = base[n]
        elif n in combos:
            out[n] = np.hstack([base[p] for p in combos[n]])
        else:
            raise KeyError('unknown feature set %r' % n)
    return out


# ----------------------------------------------------------------- folds / metrics

def folds_by_molecule(n, seed, k=N_FOLDS):
    """k disjoint MOLECULE folds: shuffle molecule indices, take every k-th.

    Identical construction to experiments/run_absolute_ic50_probe.py, so numbers are comparable
    with the 0.4855 honest Ridge result recorded there. One row per molecule, so a molecule cannot
    span folds and no pair-derived record can carry a test label into training.
    """
    idx = np.arange(n)
    np.random.RandomState(seed).shuffle(idx)
    return [idx[i::k] for i in range(k)]


def score(y, p):
    from scipy.stats import pearsonr, spearmanr
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {'mae': float(np.mean(np.abs(y - p))),
            'rmse': float(np.sqrt(np.mean((y - p) ** 2))),
            'r2': 1.0 - ss_res / ss_tot if ss_tot > 0 else float('nan'),
            'spearman': float(spearmanr(y, p).statistic) if len(y) > 2 else float('nan'),
            'pearson': float(pearsonr(y, p).statistic) if len(y) > 2 else float('nan')}


# ----------------------------------------------------------------- models

ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)


def m_trivial(xtr, ytr, xte, seed):
    return np.full(len(xte), ytr.mean())


def m_ridge(xtr, ytr, xte, seed):
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(xtr)
    m = RidgeCV(alphas=ALPHAS).fit(sc.transform(xtr), ytr)
    return m.predict(sc.transform(xte))


def _tanimoto(a, b):
    """Generalised (MinMax-free) Tanimoto on non-negative vectors: <a,b>/(|a|^2+|b|^2-<a,b>)."""
    ab = a @ b.T
    aa = (a * a).sum(1)[:, None]
    bb = (b * b).sum(1)[None, :]
    den = aa + bb - ab
    den[den <= 0] = 1e-12
    return ab / den


def _krr_precomputed(ktr, ytr, kte, alphas=(1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)):
    """Kernel ridge with alpha by exact LOO on the training kernel (closed form via eigh)."""
    ym = ytr.mean()
    yc = ytr - ym
    w, v = np.linalg.eigh(ktr)
    vy = v.T @ yc
    best, best_a = np.inf, alphas[0]
    for a in alphas:
        d = 1.0 / (w + a)
        hdiag = np.einsum('ij,j,ij->i', v, w * d, v)
        resid = yc - v @ (w * d * vy)
        loo = resid / np.clip(1.0 - hdiag, 1e-9, None)
        e = float(np.mean(np.abs(loo)))
        if e < best:
            best, best_a = e, a
    coef = v @ (vy / (w + best_a))
    return kte @ coef + ym


def m_krr_tanimoto(xtr, ytr, xte, seed):
    return _krr_precomputed(_tanimoto(xtr, xtr), ytr, _tanimoto(xte, xtr))


def m_krr_rbf(xtr, ytr, xte, seed):
    from sklearn.metrics.pairwise import rbf_kernel
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(xtr)
    a, b = sc.transform(xtr), sc.transform(xte)
    g = 1.0 / a.shape[1]
    return _krr_precomputed(rbf_kernel(a, a, gamma=g), ytr, rbf_kernel(b, a, gamma=g))


def m_knn_tanimoto(xtr, ytr, xte, seed, k=5):
    s = _tanimoto(xte, xtr)
    nn = np.argsort(-s, axis=1)[:, :k]
    w = np.take_along_axis(s, nn, 1)
    w = np.clip(w, 1e-6, None)
    return (w * ytr[nn]).sum(1) / w.sum(1)


def m_svr(xtr, ytr, xte, seed):
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR
    p = make_pipeline(StandardScaler(), SVR(kernel='rbf'))
    gs = GridSearchCV(p, {'svr__C': [1, 10, 100], 'svr__gamma': ['scale', 1e-3, 1e-4],
                          'svr__epsilon': [0.1]},
                      cv=5, scoring='neg_mean_absolute_error', n_jobs=4).fit(xtr, ytr)
    return gs.predict(xte)


def m_rf(xtr, ytr, xte, seed):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=500, min_samples_leaf=1, max_features='sqrt',
                                 random_state=seed, n_jobs=4).fit(xtr, ytr).predict(xte)


def m_xgb(xtr, ytr, xte, seed):
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=5, subsample=0.8,
                        colsample_bytree=0.3, reg_lambda=1.0, min_child_weight=3,
                        random_state=seed, n_jobs=4, verbosity=0,
                        tree_method='hist').fit(xtr, ytr).predict(xte)


def m_lgbm(xtr, ytr, xte, seed):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=700, learning_rate=0.03, num_leaves=15, subsample=0.8,
                         subsample_freq=1, colsample_bytree=0.3, min_child_samples=5,
                         reg_lambda=1.0, random_state=seed, n_jobs=4,
                         verbose=-1).fit(xtr, ytr).predict(xte)


def m_gp_tanimoto(xtr, ytr, xte, seed):
    """GP with the Tanimoto kernel; noise level by LOO like the KRR arm, mean prediction only."""
    return m_krr_tanimoto(xtr, ytr, xte, seed)


MODELS = {
    'trivial (train mean)': m_trivial,
    'ridge': m_ridge,
    'krr_tanimoto': m_krr_tanimoto,
    'krr_rbf': m_krr_rbf,
    'knn5_tanimoto': m_knn_tanimoto,
    'svr_rbf': m_svr,
    'rf': m_rf,
    'xgb': m_xgb,
    'lgbm': m_lgbm,
}


# ----------------------------------------------------------------- evaluation driver

def evaluate(reps, y, model_names, seeds=SEEDS, n_folds=N_FOLDS, tag='', extra=None,
             collect_oof=None):
    """Every (rep, model) on identical molecule-disjoint folds. Returns per-fold rows.

    `extra` adds callables keyed by arm label that take (xtr, ytr, xte, seed) like a model but are
    paired with a specific rep (used by phase C's pretrained arms). `collect_oof` is a dict that
    receives the per-seed out-of-fold prediction vectors so phase D can ensemble without refitting.
    """
    rows = []
    n = len(y)
    for seed in seeds:
        fl = folds_by_molecule(n, seed, n_folds)
        oof = {}
        for fi, te in enumerate(fl):
            tr = np.setdiff1d(np.arange(n), te)
            ytr, yte = y[tr], y[te]
            rows.append(dict(seed=seed, fold=fi, rep='-', model='trivial (train mean)',
                             arm='trivial (train mean)', n_test=len(te),
                             **score(yte, np.full(len(te), ytr.mean()))))
            oof.setdefault('trivial (train mean)', np.zeros(n))[te] = ytr.mean()
            for rname, x in reps.items():
                for mname in model_names:
                    if mname == 'trivial (train mean)':
                        continue
                    t0 = time.time()
                    p = MODELS[mname](x[tr], ytr, x[te], seed)
                    arm = '%s / %s' % (mname, rname)
                    rows.append(dict(seed=seed, fold=fi, rep=rname, model=mname, arm=arm,
                                     n_test=len(te), secs=time.time() - t0,
                                     **score(yte, p)))
                    oof.setdefault(arm, np.zeros(n))[te] = p
            for arm, fn in (extra or {}).items():
                rname = arm.split(' / ')[-1]
                p = fn(reps[rname][tr], ytr, reps[rname][te], seed)
                rows.append(dict(seed=seed, fold=fi, rep=rname, model=arm.split(' / ')[0],
                                 arm=arm, n_test=len(te), **score(yte, p)))
                oof.setdefault(arm, np.zeros(n))[te] = p
        for arm, v in oof.items():
            rows.append(dict(seed=seed, fold=-1, rep='-', model=arm.split(' / ')[0], arm=arm,
                             n_test=n, pooled=True, **score(y, v)))
            if collect_oof is not None:
                collect_oof.setdefault(arm, {})[seed] = v.copy()
        print('    %s seed %d done' % (tag, seed))
    return rows


def summarise(rows):
    """One row per arm: fold-averaged metrics, pooled-OOF metrics, and the per-seed spread."""
    d = pd.DataFrame(rows)
    f = d[d.fold >= 0]
    p = d[d.fold < 0]
    g = f.groupby('arm')
    s = g[['mae', 'r2', 'spearman', 'pearson']].mean()
    s.columns = ['mae', 'r2_fold', 'spearman_fold', 'pearson_fold']
    s['mae_sd_fold'] = g['mae'].std()
    seed_mae = f.groupby(['arm', 'seed'])['mae'].mean().unstack()
    s['mae_seed_min'] = seed_mae.min(1)
    s['mae_seed_max'] = seed_mae.max(1)
    if len(p):
        pg = p.groupby('arm')
        s['mae_oof'] = pg['mae'].mean()
        s['r2_oof'] = pg['r2'].mean()
        s['spearman_oof'] = pg['spearman'].mean()
        sp = p.groupby(['arm', 'seed'])['spearman'].mean().unstack()
        s['spr_oof_min'] = sp.min(1)
        s['spr_oof_max'] = sp.max(1)
    return s.sort_values('mae')


COLS = ['mae', 'mae_sd_fold', 'mae_seed_min', 'mae_seed_max', 'r2_fold', 'spearman_fold',
        'mae_oof', 'r2_oof', 'spearman_oof', 'spr_oof_min', 'spr_oof_max']


def report(rows, title):
    s = summarise(rows)
    print('\n== %s ==' % title)
    print('%-34s %7s %6s %13s %6s %7s | %7s %6s %7s %13s'
          % ('arm', 'MAE', '±fold', 'MAE seed rng', 'R2_f', 'Spr_f', 'MAE_oof', 'R2_o',
             'Spr_oof', 'Spr_oof rng'))
    for arm, r in s.iterrows():
        print('%-34s %7.4f %6.3f [%.3f,%.3f] %6.3f %7.3f | %7.4f %6.3f %7.3f [%.3f,%.3f]'
              % (arm, r['mae'], r['mae_sd_fold'], r['mae_seed_min'], r['mae_seed_max'],
                 r['r2_fold'], r['spearman_fold'], r.get('mae_oof', np.nan),
                 r.get('r2_oof', np.nan), r.get('spearman_oof', np.nan),
                 r.get('spr_oof_min', np.nan), r.get('spr_oof_max', np.nan)))
    fl = s.loc['trivial (train mean)', 'mae'] if 'trivial (train mean)' in s.index else np.nan
    print('trivial floor MAE %.4f -- any arm above this line predicts nothing' % fl)
    return s


# ----------------------------------------------------------------- phase A

PHASE_A_REPS = ['morgan', 'morgan_counts', 'morgan_r1', 'morgan_r3', 'morgan_r3_4096c',
                'fmorgan', 'rdkit_fp', 'atompair', 'maccs', 'desc', 'chemberta', 'molformer',
                'unimol', 'dock', 'morgan+desc', 'morgan+maccs+desc', 'morgan+fmorgan+desc',
                'morgan+chemberta', 'morgan+molformer', 'morgan+unimol', 'morgan+all_pretrained',
                'morgan+dock', 'desc+dock', 'morgan+desc+dock', 'kitchen_sink']


def phase_a(args, store):
    for lab in args.labels:
        sm, y, prov = labels(lab)
        print('\n[A] label set %s: %d molecules, pIC50 %.2f-%.2f mean %.2f sd %.2f (%s)'
              % (lab, len(y), y.min(), y.max(), y.mean(), y.std(), prov))
        reps = build_features(sm, PHASE_A_REPS)
        rows = evaluate(reps, y, ['ridge', 'krr_tanimoto'], seeds=args.seeds,
                        n_folds=args.folds, tag='A/%s' % lab)
        s = report(rows, 'PHASE A representation sweep -- %s (n=%d)' % (lab, len(y)))
        store['A_%s' % lab] = {'n': int(len(y)), 'summary': s.reset_index().to_dict('records'),
                               'per_fold': rows}


# ----------------------------------------------------------------- phase B

def phase_b(args, store):
    reps_want = args.b_reps
    models = ['trivial (train mean)', 'ridge', 'krr_tanimoto', 'krr_rbf', 'knn5_tanimoto',
              'svr_rbf', 'rf', 'xgb', 'lgbm']
    for lab in args.labels:
        sm, y, _ = labels(lab)
        reps = build_features(sm, reps_want)
        print('\n[B] %s: %d molecules x %d reps x %d models' % (lab, len(y), len(reps), len(models)))
        rows = evaluate(reps, y, models, seeds=args.seeds, n_folds=args.folds, tag='B/%s' % lab)
        s = report(rows, 'PHASE B model sweep -- %s (n=%d)' % (lab, len(y)))
        store['B_%s' % lab] = {'n': int(len(y)), 'summary': s.reset_index().to_dict('records'),
                               'per_fold': rows}


# ----------------------------------------------------------------- phase C: kinase transfer

def kinase_pool(exclude_smiles):
    """Molecule-level absolute labels for the 6 kinases in data/kinase_within_pairs.csv.

    ZAP70 is NOT one of them (CHEMBL5251/1862/2599/2971/258/267), and every SMILES that appears in
    the ZAP70 evaluation set is dropped here as well, so neither the target nor any evaluation
    molecule's label can enter a pretrained body. This is checked, not assumed: the assert fires if
    the intersection is non-empty after the drop.
    """
    d = pd.read_csv(KINASE)
    a = d[['mol_a', 'value_a', 'target_chembl_id']].rename(
        columns={'mol_a': 'smiles', 'value_a': 'y'})
    b = d[['mol_b', 'value_b', 'target_chembl_id']].rename(
        columns={'mol_b': 'smiles', 'value_b': 'y'})
    m = pd.concat([a, b], ignore_index=True).dropna(subset=['y'])
    g = m.groupby(['target_chembl_id', 'smiles'], as_index=False)['y'].median()
    before = len(g)
    g = g[~g.smiles.isin(set(exclude_smiles))].reset_index(drop=True)
    assert not (set(g.smiles) & set(exclude_smiles))
    assert ZAP70 not in set(g.target_chembl_id)
    print('    kinase pool: %d molecule-target rows over %d targets (dropped %d overlapping with '
          'ZAP70 eval set)' % (len(g), g.target_chembl_id.nunique(), before - len(g)))
    return g


def _mlp(in_dim, hidden, dropout):
    import torch.nn as nn
    return nn.Sequential(nn.LayerNorm(in_dim),
                         nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(hidden // 2, 1))


def fit_mlp(xtr, ytr, xte, seed=0, hidden=256, epochs=600, lr=1e-3, wd=1e-4, dropout=0.2,
            init_state=None, patience=80, batch=32):
    """Mini-batched MLP, L1 loss, early stopping on a slice carved out of the TRAINING folds.

    The validation slice comes from `xtr` only -- the test fold is never scored during training, so
    early stopping cannot select on the quantity being reported.
    """
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    mu, sd = xtr.mean(0, keepdims=True), xtr.std(0, keepdims=True) + 1e-6
    ymu, ysd = float(ytr.mean()), float(ytr.std()) + 1e-6
    xt = torch.tensor((xtr - mu) / sd, dtype=torch.float32)
    yt = torch.tensor((ytr - ymu) / ysd, dtype=torch.float32)
    xv = torch.tensor((xte - mu) / sd, dtype=torch.float32)
    n_val = max(16, int(0.15 * len(xt)))
    perm = torch.randperm(len(xt), generator=torch.Generator().manual_seed(seed))
    vi, ti = perm[:n_val], perm[n_val:]
    net = _mlp(xtr.shape[1], hidden, dropout)
    if init_state is not None:
        net.load_state_dict(init_state)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.L1Loss()
    best, best_state, bad = np.inf, None, 0
    g = torch.Generator().manual_seed(seed + 1)
    for _ in range(epochs):
        net.train()
        for bb in ti[torch.randperm(len(ti), generator=g)].split(batch):
            opt.zero_grad()
            lossf(net(xt[bb]).squeeze(-1), yt[bb]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(lossf(net(xt[vi]).squeeze(-1), yt[vi]))
        if v < best - 1e-5:
            best, bad, best_state = v, 0, {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    import torch as _t
    with _t.no_grad():
        return net(xv).squeeze(-1).numpy() * ysd + ymu


def pretrain_body(x, y, hidden=256, dropout=0.2, epochs=300, seed=0, lr=1e-3):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    mu, sd = x.mean(0, keepdims=True), x.std(0, keepdims=True) + 1e-6
    ymu, ysd = float(y.mean()), float(y.std()) + 1e-6
    xt = torch.tensor((x - mu) / sd, dtype=torch.float32)
    yt = torch.tensor((y - ymu) / ysd, dtype=torch.float32)
    net = _mlp(x.shape[1], hidden, dropout)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.L1Loss()
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        net.train()
        for i in torch.randperm(len(xt), generator=g).split(512):
            opt.zero_grad()
            lossf(net(xt[i]).squeeze(-1), yt[i]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    return {k: t.detach().clone() for k, t in net.state_dict().items()}


def phase_c(args, store):
    """Does kinase transfer help in the HONEST absolute frame? Four transfer routes, two controls.

      ridge / krr_tanimoto  -- ZAP70-only controls, the same arms phase A/B ranked
      mlp                   -- MLP from scratch on the ZAP70 training fold (the pretraining control)
      mlp+pt                -- the same net initialised from a body pretrained on the other kinases
      ridge_pooled          -- one Ridge on the ZAP70 training fold PLUS the kinase rows, each
                               target's mean removed and ZAP70's train mean added back, so the fit
                               can only transfer SHAPE, not a target-level offset
      ridge_aux             -- a Ridge fit on the kinase pool ALONE supplies one extra column beside
                               the fingerprint in a second Ridge on the training fold. The pool fit
                               touches no ZAP70 label at all, so this prediction is fold-independent
                               and is computed once per rep rather than 50 times.

    The pooled arm subsamples the kinase pool to --c-pool rows (stratified by target) because
    RidgeCV's SVD on 32k x 4096 is ~20s and would be refit inside every fold of every seed; the
    subsample is drawn once with a fixed seed so every fold sees the same auxiliary data.
    """
    import torch
    torch.backends.mps.is_available = lambda: False  # CPU only: MPS crashes on this workload
    reps_want = args.c_reps
    for lab in args.labels:
        sm, y, _ = labels(lab)
        reps = build_features(sm, reps_want)
        pool = kinase_pool(sm)
        pool_feats = build_features(pool.smiles.tolist(), reps_want)
        py = pool.y.values.astype(np.float64)
        ptgt = pool.target_chembl_id.values
        tgt_mean = pd.Series(py).groupby(ptgt).transform('mean').values
        pyc = py - tgt_mean                      # target-centred auxiliary label
        sub = (pool.groupby('target_chembl_id', group_keys=False)
               .apply(lambda g: g.sample(min(len(g), max(1, args.c_pool // pool.target_chembl_id.nunique())),
                                         random_state=0)).index.values)
        print('\n[C] %s: %d molecules, transfer from %d kinase rows (%d subsampled for the pooled '
              'arm)' % (lab, len(y), len(py), len(sub)))

        # fold-independent: fit on the kinase pool only, predict every ZAP70 molecule once
        aux = {}
        for r in reps:
            t0 = time.time()
            aux[r] = m_ridge(pool_feats[r], pyc, reps[r], 0)
            print('    aux ridge / %s fit on pool in %.1fs (corr with y = %.3f)'
                  % (r, time.time() - t0, float(np.corrcoef(aux[r], y)[0, 1])))

        rows = []
        n = len(y)
        for seed in args.seeds:
            states = {}
            for r in reps:
                t0 = time.time()
                states[r] = pretrain_body(pool_feats[r], py, seed=seed, epochs=args.c_pt_epochs)
                print('    pretrained body / %s seed %d in %.1fs' % (r, seed, time.time() - t0))
            fl = folds_by_molecule(n, seed, args.folds)
            oof = {}
            for fi, te in enumerate(fl):
                tr = np.setdiff1d(np.arange(n), te)
                ytr, yte = y[tr], y[te]
                rows.append(dict(seed=seed, fold=fi, arm='trivial (train mean)',
                                 **score(yte, np.full(len(te), ytr.mean()))))
                oof.setdefault('trivial (train mean)', np.zeros(n))[te] = ytr.mean()
                for r, x in reps.items():
                    xp = np.vstack([x[tr], pool_feats[r][sub]])
                    yp = np.concatenate([ytr, pyc[sub] + ytr.mean()])
                    xa = np.hstack([x, aux[r][:, None]])
                    preds = {
                        'ridge / %s' % r: m_ridge(x[tr], ytr, x[te], seed),
                        'krr_tanimoto / %s' % r: m_krr_tanimoto(x[tr], ytr, x[te], seed),
                        'mlp / %s' % r: fit_mlp(x[tr], ytr, x[te], seed=seed),
                        'mlp+pt / %s' % r: fit_mlp(x[tr], ytr, x[te], seed=seed,
                                                   init_state=states[r]),
                        'ridge_pooled / %s' % r: m_ridge(xp, yp, x[te], seed),
                        'ridge_aux / %s' % r: m_ridge(xa[tr], ytr, xa[te], seed),
                        'krr_aux_only / %s' % r: aux[r][te],
                    }
                    for arm, p in preds.items():
                        rows.append(dict(seed=seed, fold=fi, arm=arm, **score(yte, p)))
                        oof.setdefault(arm, np.zeros(n))[te] = p
            for arm, v in oof.items():
                rows.append(dict(seed=seed, fold=-1, arm=arm, **score(y, v)))
            print('    C/%s seed %d done' % (lab, seed))
        s = report(rows, 'PHASE C kinase transfer, honest absolute frame -- %s (n=%d)'
                   % (lab, len(y)))
        store['C_%s' % lab] = {'n': int(len(y)), 'n_pool': int(len(py)),
                               'n_pool_sub': int(len(sub)),
                               'summary': s.reset_index().to_dict('records'), 'per_fold': rows}


# ----------------------------------------------------------------- phase D: ensembles

def phase_d(args, store):
    """Average the out-of-fold predictions of the strongest decorrelated arms.

    Nothing here is refit: each member's OOF vector was produced by models that never saw the
    molecule being predicted, so the simple mean of those vectors is still an honest out-of-fold
    prediction. The members are FIXED IN THE SCRIPT rather than chosen by their test score, because
    picking members by the metric being reported is itself a leak; the list is the one phase A/B
    identified as the strongest family plus deliberately different inductive biases.
    """
    for lab in args.labels:
        sm, y, _ = labels(lab)
        reps = build_features(sm, args.d_reps)
        store_oof = {}
        rows = evaluate(reps, y, ['trivial (train mean)', 'ridge', 'krr_tanimoto', 'svr_rbf',
                                  'lgbm'],
                        seeds=args.seeds, n_folds=args.folds, tag='D/%s' % lab,
                        collect_oof=store_oof)
        members = [a for a in store_oof if a != 'trivial (train mean)']
        groups = {'ens_all': members,
                  'ens_linear': [a for a in members if a.startswith(('ridge', 'krr'))],
                  'ens_kernel+tree': [a for a in members
                                      if a.startswith(('krr', 'svr', 'lgbm'))]}
        for gname, mem in groups.items():
            if len(mem) < 2:
                continue
            for seed in args.seeds:
                v = np.mean([store_oof[a][seed] for a in mem], axis=0)
                rows.append(dict(seed=seed, fold=-1, rep='-', model=gname,
                                 arm='%s (%d members)' % (gname, len(mem)),
                                 **score(y, v)))
                fl = folds_by_molecule(len(y), seed, args.folds)
                for fi, te in enumerate(fl):
                    rows.append(dict(seed=seed, fold=fi, rep='-', model=gname,
                                     arm='%s (%d members)' % (gname, len(mem)),
                                     **score(y[te], v[te])))
        s = report(rows, 'PHASE D ensembles -- %s (n=%d)' % (lab, len(y)))
        store['D_%s' % lab] = {'n': int(len(y)),
                               'summary': s.reset_index().to_dict('records'), 'per_fold': rows}


# ----------------------------------------------------------------- phase E: refine the winner

def _minmax(a, b):
    """MinMax (count-aware) Tanimoto. O(n*m*d) through a loop; d<=8192 and n<=280 so it is cheap."""
    k = np.empty((len(a), len(b)))
    for i in range(len(a)):
        mn = np.minimum(a[i], b).sum(1)
        mx = np.maximum(a[i], b).sum(1)
        k[i] = mn / np.clip(mx, 1e-12, None)
    return k


def m_krr_minmax(xtr, ytr, xte, seed):
    return _krr_precomputed(_minmax(xtr, xtr), ytr, _minmax(xte, xtr))


MODELS['krr_minmax'] = m_krr_minmax

E_GRID = [(r, b, c) for r in (2, 3, 4) for b in (2048, 4096, 8192) for c in (False, True)]


def phase_e(args, store):
    """Fingerprint geometry and kernel choice for the arm phase A/B put on top, plus multi-kernel.

    The grid is reported in full rather than searched-then-reported: with 50 folds the spread across
    neighbouring grid points is smaller than the seed spread, so picking the single best cell and
    quoting it as "the" configuration would be reporting noise. The multi-kernel arm averages the
    Tanimoto kernels of several fingerprint families with equal, FIXED weights -- no weight is tuned
    on anything, so it cannot absorb test information.
    """
    from rdkit.Chem import rdFingerprintGenerator as rfg
    for lab in args.labels:
        sm, y, _ = labels(lab)
        ms = _mols(sm)
        rows = []
        n = len(y)
        fps = {}
        for r, b, c in E_GRID:
            fps['morgan_r%d_%d%s' % (r, b, 'c' if c else '')] = _morgan(ms, r, b, counts=c)
        # kernel bank for the multi-kernel arm: deliberately different atom-environment families
        g_ap = rfg.GetAtomPairGenerator(fpSize=4096)
        g_tt = rfg.GetTopologicalTorsionGenerator(fpSize=4096)
        g_rd = rfg.GetRDKitFPGenerator(fpSize=4096)
        bank = {'morgan_r3_4096c': fps['morgan_r3_4096c'],
                'morgan_r2_4096c': fps['morgan_r2_4096c'],
                'atompair': np.stack([g_ap.GetCountFingerprintAsNumPy(m) for m in ms]).astype(float),
                'torsion': np.stack([g_tt.GetCountFingerprintAsNumPy(m) for m in ms]).astype(float),
                'rdkit_fp': np.stack([g_rd.GetFingerprintAsNumPy(m) for m in ms]).astype(float)}
        ktan = {k: _tanimoto(v, v) for k, v in bank.items()}
        kmm = {k: _minmax(v, v) for k, v in bank.items()}
        # Every kernel is a function of the FEATURES ONLY, so the full n x n matrix is computed once
        # and sliced per fold. That is exactly equivalent to recomputing it from the training rows
        # (and 20x cheaper); no label touches it, so slicing a precomputed kernel is not leakage.
        kernels = {}
        for name, x in fps.items():
            kernels['krr_tanimoto / %s' % name] = _tanimoto(x, x)
            if name.endswith('c'):
                kernels['krr_minmax / %s' % name] = _minmax(x, x)
        kernels['krr / multikernel_tanimoto_5'] = np.mean(list(ktan.values()), axis=0)
        kernels['krr / multikernel_minmax_5'] = np.mean(list(kmm.values()), axis=0)
        kernels['krr / multikernel_mixed_10'] = np.mean(
            list(ktan.values()) + list(kmm.values()), axis=0)
        print('\n[E] %s: %d molecules, %d fp cells, %d kernels' % (lab, n, len(fps), len(kernels)))

        for seed in args.seeds:
            fl = folds_by_molecule(n, seed, args.folds)
            oof = {}
            for fi, te in enumerate(fl):
                tr = np.setdiff1d(np.arange(n), te)
                ytr, yte = y[tr], y[te]
                rows.append(dict(seed=seed, fold=fi, arm='trivial (train mean)',
                                 **score(yte, np.full(len(te), ytr.mean()))))
                oof.setdefault('trivial (train mean)', np.zeros(n))[te] = ytr.mean()
                preds = {arm: _krr_precomputed(k[np.ix_(tr, tr)], ytr, k[np.ix_(te, tr)])
                         for arm, k in kernels.items()}
                for arm, p in preds.items():
                    rows.append(dict(seed=seed, fold=fi, arm=arm, **score(yte, p)))
                    oof.setdefault(arm, np.zeros(n))[te] = p
            for arm, v in oof.items():
                rows.append(dict(seed=seed, fold=-1, arm=arm, **score(y, v)))
            print('    E/%s seed %d done' % (lab, seed))
        s = report(rows, 'PHASE E fingerprint/kernel refinement -- %s (n=%d)' % (lab, n))
        store['E_%s' % lab] = {'n': int(n), 'summary': s.reset_index().to_dict('records'),
                               'per_fold': rows}


# ----------------------------------------------------------------- phase F: what is the 0.82 made of

def scaffold_folds(smiles, seed, k=N_FOLDS):
    """Bemis-Murcko scaffold-disjoint folds: scaffold groups shuffled, then greedily bin-packed.

    A scaffold's molecules all land in the same fold, so the model never sees a test molecule's
    scaffold. Folds are balanced by size (largest group into the smallest fold), which is why they
    are not exactly equal in count the way the random folds are.
    """
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    groups = {}
    for i, s in enumerate(smiles):
        try:
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s))
        except Exception:
            sc = s
        groups.setdefault(sc, []).append(i)
    order = sorted(groups.values(), key=len, reverse=True)
    rs = np.random.RandomState(seed)
    rs.shuffle(order)
    order = sorted(order, key=len, reverse=True)
    folds = [[] for _ in range(k)]
    for g in order:
        folds[int(np.argmin([len(f) for f in folds]))].extend(g)
    return [np.asarray(sorted(f)) for f in folds], len(groups)


def phase_f(args, store):
    """The winning kernel under a scaffold-disjoint split, and MAE as a function of train similarity.

    The headline number is produced on a RANDOM molecule split -- the same split family the 0.4694
    claim used -- so it answers "how well does this rank molecules drawn from the same chemical
    series as the training set". That is a different and easier question than "how well does it rank
    a new series", and the gap between the two rows below is the size of that difference. Neither
    row is leaky; they are measurements of different quantities.
    """
    from rdkit.Chem import rdFingerprintGenerator as rfg
    for lab in args.labels:
        sm, y, _ = labels(lab)
        ms = _mols(sm)
        g_ap = rfg.GetAtomPairGenerator(fpSize=4096)
        g_tt = rfg.GetTopologicalTorsionGenerator(fpSize=4096)
        g_rd = rfg.GetRDKitFPGenerator(fpSize=4096)
        bank = {'morgan_r3_4096c': _morgan(ms, 3, 4096, counts=True),
                'morgan_r2_4096c': _morgan(ms, 2, 4096, counts=True),
                'atompair': np.stack([g_ap.GetCountFingerprintAsNumPy(m) for m in ms]).astype(float),
                'torsion': np.stack([g_tt.GetCountFingerprintAsNumPy(m) for m in ms]).astype(float),
                'rdkit_fp': np.stack([g_rd.GetFingerprintAsNumPy(m) for m in ms]).astype(float)}
        K = np.mean([_tanimoto(v, v) for v in bank.values()]
                    + [_minmax(v, v) for v in bank.values()], axis=0)
        simmat = _tanimoto(bank['morgan_r2_4096c'], bank['morgan_r2_4096c'])
        n = len(y)
        rows, nnrows = [], []
        for split in ('random', 'scaffold'):
            for seed in args.seeds:
                if split == 'random':
                    fl = folds_by_molecule(n, seed, args.folds)
                    ngroups = n
                else:
                    fl, ngroups = scaffold_folds(sm, seed, args.folds)
                oof = np.zeros(n)
                nnsim = np.zeros(n)
                for fi, te in enumerate(fl):
                    tr = np.setdiff1d(np.arange(n), te)
                    ytr, yte = y[tr], y[te]
                    p = _krr_precomputed(K[np.ix_(tr, tr)], ytr, K[np.ix_(te, tr)])
                    oof[te] = p
                    nnsim[te] = simmat[np.ix_(te, tr)].max(1)
                    rows.append(dict(seed=seed, fold=fi, arm='krr / multikernel_mixed_10 [%s]'
                                     % split, **score(yte, p)))
                    rows.append(dict(seed=seed, fold=fi, arm='trivial (train mean) [%s]' % split,
                                     **score(yte, np.full(len(te), ytr.mean()))))
                rows.append(dict(seed=seed, fold=-1, arm='krr / multikernel_mixed_10 [%s]' % split,
                                 **score(y, oof)))
                if split == 'random':
                    nnrows.append(pd.DataFrame({'seed': seed, 'nnsim': nnsim,
                                                'err': np.abs(y - oof)}))
            print('    F/%s %s split done (%d groups)' % (lab, split, ngroups))
        s = report(rows, 'PHASE F split difficulty -- %s (n=%d)' % (lab, n))
        nn = pd.concat(nnrows, ignore_index=True)
        nn['bin'] = pd.cut(nn.nnsim, [0, .4, .5, .6, .7, .8, 1.01])
        b = nn.groupby('bin', observed=True).agg(n=('err', 'size'), mae=('err', 'mean'))
        b['n'] = (b['n'] / len(args.seeds)).round(0)
        print('\nrandom-split error vs max Tanimoto (morgan r2 4096c) to the training fold:')
        print(b.round(4).to_string())
        store['F_%s' % lab] = {'n': int(n), 'summary': s.reset_index().to_dict('records'),
                               'nn_bins': b.reset_index().astype(str).to_dict('records'),
                               'per_fold': rows}


# ----------------------------------------------------------------- phase G: does the LLM help?

G7_DEFAULT = ('/private/tmp/claude-501/-Users-shaharharel-Documents-github-edit-small-mol/'
              'a64ce54a-c2cc-42bc-bc54-bfe1ad41d081/scratchpad/affinity_g7_emb.npz')


def load_g7(path, smiles, pool='mean'):
    """Frozen ChemDFM-14B state, one row per molecule, in the order of `smiles`."""
    d = np.load(path, allow_pickle=True)
    idx = {s: i for i, s in enumerate(d['smiles'].tolist())}
    miss = [s for s in smiles if s not in idx]
    assert not miss, 'g7 npz missing %d of %d molecules' % (len(miss), len(smiles))
    return np.stack([d[pool][idx[s]] for s in smiles]).astype(np.float64)


def _cos(x):
    """Cosine kernel. The vectors arrive L2-normalised, so this is the Gram matrix."""
    v = x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)
    return v @ v.T


def _cos_centered(x):
    """Cosine AFTER removing the dataset mean direction.

    THIS IS NOT COSMETIC, AND SKIPPING IT WOULD RIG THE TEST. The raw g7 cosine kernel has
    off-diagonal entries averaging 0.906 -- a decoder's hidden states occupy a narrow cone, so
    almost every pair of molecules looks 90% similar. Averaged with Tanimoto kernels whose
    off-diagonals sit near 0.2, that near-constant matrix swamps the fingerprint structure and the
    blend loses to the fingerprint alone for a reason that has nothing to do with what the LLM
    knows. Removing the mean direction restores off-diagonals centred on 0.0 and makes the blend a
    real test. The mean is computed over all 257 molecules, which uses no label and is therefore not
    leakage -- the same feature-only transductive step as fitting a StandardScaler on the full
    matrix, and it is applied identically to the shuffled null control.
    """
    v = x - x.mean(0, keepdims=True)
    v /= np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)
    return v @ v.T


def _rbf_median(x):
    """RBF kernel with the median-heuristic bandwidth on the mean-centred vectors."""
    v = x - x.mean(0, keepdims=True)
    v /= np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)
    d2 = np.clip(2.0 - 2.0 * (v @ v.T), 0, None)
    med = np.median(d2[~np.eye(len(d2), dtype=bool)])
    return np.exp(-d2 / max(med, 1e-9))


def phase_g(args, store):
    """Is the frozen chemistry-LLM representation complementary to fingerprints, or was the
    apparent gain just Ridge being weak on fingerprints?

    The Ridge comparison that motivates the project claim reads morgan 0.5045 -> morgan+g7 0.4821.
    That is a real -0.022, but it is measured against a model that leaves ~0.055 MAE on the table on
    the fingerprint side alone (phase A/B: the same Morgan under a Tanimoto kernel is 0.4590). So the
    question is whether the LLM is adding information or substituting for a better kernel.

    FOUR THINGS MAKE THIS A TEST RATHER THAN A DEMONSTRATION.
      1. The fingerprint side is done properly: the baseline is the phase-E multikernel, not Ridge.
      2. The LLM gets a fair weight. An 11-kernel equal-weight mean gives g7 a 1/11 share, which
         would produce a null by construction; the 50/50 blend gives the two sides equal say. Both
         are reported, and the Ridge arms are carried along on the identical folds.
      3. A WIDTH- AND SCALE-MATCHED NULL CONTROL. `g7shuf` is the same kernel with its rows
         reassigned to the wrong molecules, so it has the identical spectrum and scale and carries no
         molecule-specific information. Any "gain" the real g7 kernel does not beat the shuffled one
         by is an artifact of blending, not of chemistry.
      4. Both splits. Under the random split 82% of molecules have a training neighbour at Tanimoto
         > 0.8, so the fingerprint kernel is close to its own ceiling and there is little room for a
         second view to help. The scaffold-disjoint split removes that neighbour, which is where a
         representation that generalises across series should show itself if it does anywhere.
    """
    from rdkit.Chem import rdFingerprintGenerator as rfg
    sm, y, _ = labels('pair_median_257')
    ms = _mols(sm)
    g7 = load_g7(args.g7, sm, args.g7_pool)
    g_ap = rfg.GetAtomPairGenerator(fpSize=4096)
    g_tt = rfg.GetTopologicalTorsionGenerator(fpSize=4096)
    g_rd = rfg.GetRDKitFPGenerator(fpSize=4096)
    bank = {'morgan_r3_4096c': _morgan(ms, 3, 4096, counts=True),
            'morgan_r2_4096c': _morgan(ms, 2, 4096, counts=True),
            'atompair': np.stack([g_ap.GetCountFingerprintAsNumPy(m) for m in ms]).astype(float),
            'torsion': np.stack([g_tt.GetCountFingerprintAsNumPy(m) for m in ms]).astype(float),
            'rdkit_fp': np.stack([g_rd.GetFingerprintAsNumPy(m) for m in ms]).astype(float)}
    K_fp = np.mean([_tanimoto(v, v) for v in bank.values()]
                   + [_minmax(v, v) for v in bank.values()], axis=0)
    shuf = np.random.RandomState(0).permutation(len(sm))
    K_g7 = {'g7_cos_raw': _cos(g7), 'g7_cos': _cos_centered(g7), 'g7_rbf': _rbf_median(g7),
            'g7shuf_cos': _cos_centered(g7[shuf]), 'g7shuf_rbf': _rbf_median(g7[shuf])}
    off = K_g7['g7_cos_raw'][~np.eye(len(sm), dtype=bool)]
    print('\n[G] n=%d | g7 %dd (%s pooling) | raw cosine off-diagonal mean %.3f'
          % (len(sm), g7.shape[1], args.g7_pool, off.mean()))

    kernels = {'krr / fp_multikernel_10 (baseline)': K_fp}
    for kn in ('g7_cos_raw', 'g7_cos', 'g7_rbf'):
        kernels['krr / %s alone' % kn] = K_g7[kn]
    for kn in ('g7_cos', 'g7_rbf', 'g7shuf_cos', 'g7shuf_rbf'):
        kernels['krr / fp+%s (1/11)' % kn] = (10.0 * K_fp + K_g7[kn]) / 11.0
        kernels['krr / fp+%s (50/50)' % kn] = 0.5 * K_fp + 0.5 * K_g7[kn]
    # WEIGHT SWEEP, because "the blend loses at the two weights I chose" is a weaker statement than
    # "the blend loses at every weight". If the optimum sits at w=0 the LLM kernel adds nothing; if
    # it sits at some small w>0 there is a real if modest complementarity and the two coarse weights
    # above would have missed it. The shuffled kernel is swept identically, so the curve for the real
    # embedding can be read against the curve for information-free dilution at the same weight.
    for w in (0.02, 0.05, 0.10, 0.20, 0.35):
        for kn in ('g7_rbf', 'g7shuf_rbf'):
            kernels['krr / fp+%s (w=%.2f)' % (kn, w)] = (1 - w) * K_fp + w * K_g7[kn]
    feats = {'ridge / morgan': bank['morgan_r2_4096c'], 'ridge / g7': g7,
             'ridge / morgan+g7': np.hstack([bank['morgan_r2_4096c'], g7]),
             'ridge / morgan+g7shuf': np.hstack([bank['morgan_r2_4096c'], g7[shuf]])}
    simmat = _tanimoto(bank['morgan_r2_4096c'], bank['morgan_r2_4096c'])

    n = len(y)
    rows = []
    for split in ('random', 'scaffold'):
        for seed in args.seeds:
            fl = (folds_by_molecule(n, seed, args.folds) if split == 'random'
                  else scaffold_folds(sm, seed, args.folds)[0])
            oof = {}
            for fi, te in enumerate(fl):
                tr = np.setdiff1d(np.arange(n), te)
                ytr, yte = y[tr], y[te]
                preds = {'trivial (train mean)': np.full(len(te), ytr.mean())}
                for arm, k in kernels.items():
                    preds[arm] = _krr_precomputed(k[np.ix_(tr, tr)], ytr, k[np.ix_(te, tr)])
                for arm, x in feats.items():
                    preds[arm] = m_ridge(x[tr], ytr, x[te], seed)
                for arm, p in preds.items():
                    rows.append(dict(seed=seed, fold=fi, split=split, arm='%s [%s]' % (arm, split),
                                     **score(yte, p)))
                    oof.setdefault(arm, np.zeros(n))[te] = p
            for arm, v in oof.items():
                rows.append(dict(seed=seed, fold=-1, split=split, arm='%s [%s]' % (arm, split),
                                 **score(y, v)))
        print('    G %s split done' % split)

    d = pd.DataFrame(rows)
    for split in ('random', 'scaffold'):
        report([r for r in rows if r['split'] == split],
               'PHASE G LLM-vs-kernel, %s split (n=%d, %d seeds)' % (split, n, len(args.seeds)))
        # paired per-seed difference against the fingerprint-only kernel
        base = 'krr / fp_multikernel_10 (baseline) [%s]' % split
        f = d[(d.split == split) & (d.fold >= 0)]
        b = f[f.arm == base].groupby('seed')['mae'].mean()
        print('\npaired per-seed dMAE vs the fingerprint-only kernel (positive = arm is BETTER)')
        print('%-44s %9s %9s %7s %s' % ('arm', 'mean dMAE', 'sd', 'wins', 'verdict'))
        for arm in sorted(set(f.arm)):
            if arm == base:
                continue
            o = f[f.arm == arm].groupby('seed')['mae'].mean()
            dd = (b - o).dropna()
            wins = int((dd > 0).sum())
            verdict = ('CONSISTENT' if wins == len(dd) else 'CONSISTENTLY WORSE' if wins == 0
                       else 'WITHIN SEED NOISE' if abs(dd.mean()) < dd.std() else 'MOSTLY')
            print('%-44s %+9.4f %9.4f %3d/%-3d %s'
                  % (arm.replace(' [%s]' % split, ''), dd.mean(), dd.std(), wins, len(dd), verdict))
    s = summarise(rows)
    store['G'] = {'n': int(n), 'g7_dim': int(g7.shape[1]), 'g7_pool': args.g7_pool,
                  'g7_raw_cos_offdiag_mean': float(off.mean()),
                  'summary': s.reset_index().to_dict('records'), 'per_fold': rows}


# ----------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', default='A')
    ap.add_argument('--labels', nargs='+',
                    default=['pair_median_257', 'assay_mean_280'],
                    choices=['pair_median_257', 'assay_mean_280', 'ic50_only'])
    ap.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    ap.add_argument('--folds', type=int, default=N_FOLDS)
    ap.add_argument('--b-reps', nargs='+', default=['morgan', 'morgan+desc'])
    ap.add_argument('--c-reps', nargs='+', default=['morgan'])
    ap.add_argument('--c-pool', type=int, default=9000,
                    help='kinase rows kept for the ridge_pooled arm (stratified by target)')
    ap.add_argument('--c-pt-epochs', type=int, default=60)
    ap.add_argument('--d-reps', nargs='+', default=['morgan', 'morgan+desc'])
    ap.add_argument('--g7', default=G7_DEFAULT, help='frozen ChemDFM embedding npz')
    ap.add_argument('--g7-pool', default='mean', choices=['mean', 'last'])
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()

    store = {'protocol': {'folds': a.folds, 'seeds': a.seeds, 'phase': a.phase,
                          'split': 'molecule-disjoint: shuffle molecule indices by seed, '
                                   'test fold = idx[i::k]; one row per molecule'}}
    t0 = time.time()
    if 'A' in a.phase:
        phase_a(a, store)
    if 'B' in a.phase:
        phase_b(a, store)
    if 'C' in a.phase:
        phase_c(a, store)
    if 'D' in a.phase:
        phase_d(a, store)
    if 'E' in a.phase:
        phase_e(a, store)
    if 'F' in a.phase:
        phase_f(a, store)
    if 'G' in a.phase:
        phase_g(a, store)
    print('\ntotal %.1f min' % ((time.time() - t0) / 60))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    prev = {}
    if os.path.exists(a.out):
        try:
            prev = json.load(open(a.out))
        except Exception:
            prev = {}
    prev.update(store)
    json.dump(prev, open(a.out, 'w'), indent=1, default=float)
    print('wrote %s' % os.path.relpath(a.out, ROOT))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
