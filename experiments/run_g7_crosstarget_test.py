#!/usr/bin/env python3
"""Does a frozen chemistry-LLM embedding help beyond fingerprints, across many targets?

    python experiments/run_g7_crosstarget_test.py --workers 8
    python experiments/run_g7_crosstarget_test.py --targets CHEMBL203,CHEMBL2803 --seeds 0

THE PRE-REGISTRATION IS `experiments/PREREG_g7_crosstarget.md` AND IT IS BINDING. Arms, splits,
alpha, the blend-weight grid, the primary endpoint and the mechanism covariate were all fixed
before any number from this script existed. Read it before changing anything here; a change that
contradicts it has to be appended there with a date and a reason.

WHY THIS EXISTS. The claim "a frozen chemistry LLM complements Morgan fingerprints" was measured on
7 targets and died twice, both times from a choice made after seeing numbers:

  1. FINGERPRINT. The original 7/7, p=0.0156 used Morgan 2048-bit BINARY. With substructure COUNTS
     at 4096 bits the same test gives 6/7, p=0.125. Two thirds of the "LLM gain" was slack in an
     under-specified fingerprint.
  2. BASELINE STRENGTH. On ZAP70, against a Tanimoto/MinMax multikernel over count fingerprints
     (MAE 0.4450), adding a g7 kernel helped in 0/10 seeds at EVERY blend weight, loss monotone in
     the weight. Against plain RidgeCV on counts the same embedding is worth +0.008.

So "beyond fingerprints" is two questions, and this script asks both. Arm B vs A is the generous
test (H1). Arm F vs E is the one worth having (H2). If F loses while B wins, the only statement the
data licenses is that the embedding SUBSTITUTES for fingerprint engineering rather than adding to
it -- which is a much weaker claim than the project has been making.

Seven targets cannot settle it either way: the binomial p floors at 0.0156 at n=7, so one loss puts
you at 0.125 with no path back to significance. 88 targets at a 0.65 win rate gives p~0.003.

NO TEST LABEL TOUCHES ANY SELECTION STEP. KRR alpha and the blend weight w are both chosen by exact
leave-one-out on the TRAINING kernel, closed form from one eigendecomposition. Test-label checkpoint
selection is the bug that produced the fake ZAP70 MAE 0.469 that this whole line of work was
measured against for seven months; it is not repeated here.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

# THESE MUST PRECEDE `import numpy`. OpenBLAS/MKL read the thread count once, when the shared
# library loads, which happens on the numpy import -- setting them afterwards is a silent no-op.
# It was a no-op here for one full run: 6 worker processes each spawned 8 BLAS threads on an
# 8-vCPU host, load average 47, and ten hours produced zero finished targets.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, 'data/affinity_bench/multitarget_shared_min300.csv')
EMB = os.path.join(ROOT, 'data/embedding_cache/affinity_base_emb_min300.npz')
OUT = os.path.join(ROOT, 'results/paper_evaluation/g7_crosstarget_test.json')

ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
W_GRID = (0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50)   # w=0 IS in the grid: the selector may decline g7
RIDGE_ALPHAS = np.logspace(-2, 4, 25)


# --------------------------------------------------------------------------- fingerprints

def fp_bank(smiles):
    """The five fingerprints the multikernel averages over. Counts everywhere they exist.

    Morgan r2 AND r3 are both present because they disagree about how much of a molecule an
    environment should cover, and the point of a multikernel is to not have to choose.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator as rfg
    RDLogger.DisableLog('rdApp.*')
    ms = [Chem.MolFromSmiles(s) for s in smiles]
    bad = [i for i, m in enumerate(ms) if m is None]
    if bad:
        raise ValueError('unparseable SMILES at %d positions, e.g. %r' % (len(bad), smiles[bad[0]]))
    g2 = rfg.GetMorganGenerator(radius=2, fpSize=4096)
    g3 = rfg.GetMorganGenerator(radius=3, fpSize=4096)
    gap = rfg.GetAtomPairGenerator(fpSize=4096)
    gtt = rfg.GetTopologicalTorsionGenerator(fpSize=4096)
    grd = rfg.GetRDKitFPGenerator(fpSize=4096)
    f = lambda g, counts=True: np.stack(
        [(g.GetCountFingerprintAsNumPy(m) if counts else g.GetFingerprintAsNumPy(m))
         for m in ms]).astype(np.float32)
    return {'morgan_r3_4096c': f(g3), 'morgan_r2_4096c': f(g2), 'atompair': f(gap),
            'torsion': f(gtt), 'rdkit_fp': f(grd, counts=False)}


def murcko(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog('rdApp.*')
    out = []
    for s in smiles:
        try:
            out.append(MurckoScaffold.MurckoScaffoldSmiles(smiles=s, includeChirality=False) or s)
        except Exception:
            out.append(s)
    return out


# --------------------------------------------------------------------------- kernels

def k_tanimoto(X):
    """Generalised (count) Tanimoto: <a,b> / (|a|^2 + |b|^2 - <a,b>)."""
    G = X @ X.T
    d = np.diag(G).copy()
    den = d[:, None] + d[None, :] - G
    return G / np.clip(den, 1e-12, None)


def k_minmax(X):
    """MinMax, the count-aware Tanimoto: sum_i min(a_i,b_i) / sum_i max(a_i,b_i).

    Computed over each row's NONZERO columns only. min(a,b)=0 wherever a=0 and counts are
    non-negative, so slicing to row i's support is exact, not an approximation -- and it turns an
    n^2*4096 loop into n^2*k with k the ~60 nonzeros a molecule actually has. On the largest target
    here that is the difference between minutes and seconds per kernel.
    """
    n = len(X)
    rs = X.sum(1)
    smin = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        idx = np.nonzero(X[i])[0]
        if len(idx) == 0:
            smin[i] = 0.0
            continue
        smin[i] = np.minimum(X[:, idx], X[i, idx]).sum(1)
    smax = rs[:, None] + rs[None, :] - smin
    return smin / np.clip(smax, 1e-12, None)


def gram(X):
    return (X @ X.T).astype(np.float64)


def centred_cosine_from_gram(G, Xmu, mumu):
    """Cosine kernel of features centred on the TRAIN-fold mean, from precomputed pieces.

    Centring is mandatory for g7: raw off-diagonal cosine averages 0.906 because decoder hidden
    states occupy a narrow cone, so an uncentred kernel is nearly constant and KRR can do nothing
    with it. Centring on the train mean (not the global mean) keeps it strictly non-transductive,
    and the rank-1 algebra below means it costs O(n^2) per fold instead of recomputing an n x 5120
    product.
    """
    Gt = G - Xmu[:, None] - Xmu[None, :] + mumu
    d = np.sqrt(np.clip(np.diag(Gt), 1e-12, None))
    return Gt / np.outer(d, d)


# --------------------------------------------------------------------------- estimators

def krr_loo(Ktr, ytr, Kte, alphas=ALPHAS):
    """Kernel ridge; alpha by EXACT leave-one-out on the training kernel. No test label involved.

    Returns (test predictions, chosen alpha, loo mae). One eigendecomposition serves every alpha.
    """
    w, V = np.linalg.eigh(Ktr)
    Vty = V.T @ ytr
    best = (np.inf, alphas[0], None)
    for a in alphas:
        inv = 1.0 / (w + a)
        # LOO residual for kernel ridge: e_i = (y_i - yhat_i) / (1 - H_ii), H = V diag(w/(w+a)) V^T
        H_diag = ((V ** 2) * (w * inv)[None, :]).sum(1)
        yhat = V @ (inv * w * Vty)
        r = (ytr - yhat) / np.clip(1.0 - H_diag, 1e-8, None)
        m = np.mean(np.abs(r))
        if m < best[0]:
            best = (m, a, inv)
    _, a, inv = best
    dual = V @ (inv * Vty)
    return Kte @ dual, a, best[0]


def krr_blend(K_fp, K_g7, tr, te, ytr, w_grid=W_GRID):
    """Pick w AND alpha by LOO on the training kernel, then predict. w=0 is allowed."""
    best = (np.inf, 0.0, None)
    for w in w_grid:
        K = K_fp if w == 0.0 else (1.0 - w) * K_fp + w * K_g7
        p, a, loo = krr_loo(K[np.ix_(tr, tr)], ytr, K[np.ix_(te, tr)])
        if loo < best[0]:
            best = (loo, w, p)
    return best[2], best[1]


def ridge(Xtr, ytr, Xte):
    """RidgeCV on standardised features, as pre-registered.

    `gcv_mode='eigen'` is a SOLVER hint, not a methodology change: it computes the n x n Gram and
    eigendecomposes that, instead of taking an SVD of the n x 9216 feature matrix. The alpha chosen
    and the predictions returned are identical; only the arithmetic path differs. It matters here
    because p >> n on the fused arm, where the SVD dominated the whole run -- on the largest target
    (n=2218) that one call was tens of seconds, times 4 arms times 60 folds.
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    m = RidgeCV(alphas=RIDGE_ALPHAS, gcv_mode='eigen').fit(sc.transform(Xtr), ytr)
    return m.predict(sc.transform(Xte))


# --------------------------------------------------------------------------- splits

def folds_random(n, seed, k):
    idx = np.random.RandomState(seed).permutation(n)
    return [np.sort(f) for f in np.array_split(idx, k)]


def folds_scaffold(scaffs, seed, k):
    """Murcko scaffold-disjoint folds, greedily packed largest-group-first into the lightest fold."""
    groups = collections.defaultdict(list)
    for i, s in enumerate(scaffs):
        groups[s].append(i)
    g = list(groups.values())
    rng = np.random.RandomState(seed)
    rng.shuffle(g)
    g.sort(key=len, reverse=True)
    buckets = [[] for _ in range(k)]
    for grp in g:
        buckets[int(np.argmin([len(b) for b in buckets]))].extend(grp)
    return [np.sort(np.array(b, dtype=int)) for b in buckets if len(b)]


# --------------------------------------------------------------------------- per-target run

def score(y, p):
    from scipy.stats import spearmanr
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss = float(np.sum((y - y.mean()) ** 2))
    return {'mae': float(np.mean(np.abs(y - p))),
            'r2': float(1.0 - np.sum((y - p) ** 2) / ss) if ss > 0 else float('nan'),
            'spearman': float(spearmanr(y, p).correlation) if len(y) > 2 else float('nan')}


def run_target(args_tuple):
    """g7 arrives PRE-SLICED from the parent -- see the note in main(). Do not load EMB here."""
    tgt, sm, y, g7, seeds, k, do_scaffold = args_tuple
    n = len(y)
    try:
        bank = fp_bank(sm)
    except ValueError as e:
        return {'target': tgt, 'error': str(e)}
    g7 = np.asarray(g7, dtype=np.float64)

    fp_primary = bank['morgan_r3_4096c']
    K_fp = np.mean([k_tanimoto(v) for v in bank.values()]
                   + [k_minmax(v) for v in bank.values()], axis=0)
    G7G = gram(g7)
    rng = np.random.RandomState(0)
    shuf = rng.permutation(n)
    G7S = gram(g7[shuf])

    # density covariate: how close is each test molecule to the nearest training molecule
    S = k_minmax(fp_primary)
    np.fill_diagonal(S, -1.0)

    feats = {'A ridge/morgan': fp_primary,
             'B ridge/morgan+g7': np.hstack([fp_primary, g7]),
             'C ridge/g7': g7,
             'D ridge/morgan+g7shuf': np.hstack([fp_primary, g7[shuf]])}

    rows, dens, wsel = [], [], []
    splits = ['random'] + (['scaffold'] if do_scaffold else [])
    scaffs = murcko(sm) if do_scaffold else None
    for split in splits:
        for seed in seeds:
            fl = (folds_random(n, seed, k) if split == 'random'
                  else folds_scaffold(scaffs, seed, k))
            for te in fl:
                tr = np.setdiff1d(np.arange(n), te)
                if len(tr) < 20 or len(te) < 2:
                    continue
                ytr, yte = y[tr], y[te]
                if split == 'random' and seed == seeds[0]:
                    dens.append(float(np.median(S[np.ix_(te, tr)].max(1))))
                preds = {'H trivial': np.full(len(te), ytr.mean())}
                for arm, X in feats.items():
                    preds[arm] = ridge(X[tr], ytr, X[te])
                mu = g7[tr].mean(0)
                K_g7 = centred_cosine_from_gram(G7G, g7 @ mu, float(mu @ mu))
                mus = g7[shuf][tr].mean(0)
                K_g7s = centred_cosine_from_gram(G7S, g7[shuf] @ mus, float(mus @ mus))
                preds['E krr/fp_multikernel'] = krr_loo(
                    K_fp[np.ix_(tr, tr)], ytr, K_fp[np.ix_(te, tr)])[0]
                pF, wF = krr_blend(K_fp, K_g7, tr, te, ytr)
                preds['F krr/fp+g7'] = pF
                pG, _ = krr_blend(K_fp, K_g7s, tr, te, ytr)
                preds['G krr/fp+g7shuf'] = pG
                if split == 'random':
                    wsel.append(wF)
                for arm, p in preds.items():
                    rows.append(dict(split=split, seed=seed, arm=arm, **score(yte, p)))

    df = pd.DataFrame(rows)
    summ = {}
    for split in splits:
        d = df[df.split == split].groupby('arm')[['mae', 'r2', 'spearman']].mean()
        summ[split] = d.reset_index().to_dict('records')
    return {'target': tgt, 'n': int(n), 'summary': summ,
            'density': float(np.mean(dens)) if dens else None,
            'w_selected_mean': float(np.mean(wsel)) if wsel else None,
            'w_selected_zero_frac': float(np.mean([w == 0.0 for w in wsel])) if wsel else None,
            'per_fold': rows}


# --------------------------------------------------------------------------- endpoint

def sign_test(deltas):
    """Two-sided binomial sign test + Wilcoxon + bootstrap CI on the mean. Ties dropped, reported."""
    from scipy.stats import binomtest, wilcoxon
    d = np.asarray([x for x in deltas if np.isfinite(x)])
    nz = d[d != 0]
    wins = int((nz > 0).sum())
    out = {'n': int(len(d)), 'n_ties': int((d == 0).sum()), 'wins': wins,
           'mean_delta': float(d.mean()) if len(d) else float('nan')}
    out['binomial_p'] = float(binomtest(wins, len(nz), 0.5).pvalue) if len(nz) else float('nan')
    try:
        out['wilcoxon_p'] = float(wilcoxon(nz).pvalue) if len(nz) >= 6 else float('nan')
    except Exception:
        out['wilcoxon_p'] = float('nan')
    rng = np.random.RandomState(0)
    if len(d):
        bs = [rng.choice(d, len(d), replace=True).mean() for _ in range(5000)]
        out['mean_ci95'] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default=BENCH)
    ap.add_argument('--min-mols', type=int, default=300)
    ap.add_argument('--folds', type=int, default=10)
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--targets', default='')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument('--no-scaffold', action='store_true')
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(',') if x.strip() != '']

    df = pd.read_csv(a.bench)
    # LOAD THE EMBEDDINGS EXACTLY ONCE, HERE. `emb['mean']` is a 45269 x 5120 compressed array;
    # every attribute access decompresses the whole 927 MB of it. An earlier version read it inside
    # run_target's list comprehension, which decompressed it once PER MOLECULE and, with several
    # workers each holding a copy, took the process pool down with an OOM that surfaces only as
    # BrokenProcessPool. Each target's rows are sliced out below and shipped in the job tuple, so a
    # worker's footprint is bounded by its own target (45 MB at the largest), not by the bench.
    emb = np.load(EMB, allow_pickle=True)
    emb_mean = emb['mean']
    pos = {str(s): i for i, s in enumerate(emb['smiles'])}
    have = set(pos)
    df = df[df.smiles.astype(str).isin(have)]
    cnt = df.groupby('target_chembl_id').smiles.nunique()
    keep = sorted(cnt[cnt >= a.min_mols].index)
    if a.targets:
        want = set(a.targets.split(','))
        keep = [t for t in keep if t in want]
    dropped = {t: int(c) for t, c in cnt.items() if c < a.min_mols}
    print('[bench] %d targets with >=%d embedded molecules (dropped %d below threshold)'
          % (len(keep), a.min_mols, len(dropped)), flush=True)

    jobs = []
    for t in keep:
        d = df[df.target_chembl_id == t].groupby('smiles', as_index=False).y.mean()
        sm = d.smiles.astype(str).tolist()
        # slice this target's vectors HERE, in the parent, and ship them in the job -- see the
        # comment above `emb_mean`. float32 keeps the pickle to the worker small (45 MB worst case).
        g7 = np.asarray(emb_mean[[pos[s] for s in sm]], dtype=np.float32)
        jobs.append((t, sm, d.y.to_numpy(float), g7, seeds, a.folds, not a.no_scaffold))
    jobs.sort(key=lambda j: -len(j[2]))        # biggest first: better load balance

    results = []
    if a.workers > 1:
        import concurrent.futures as cf
        with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
            for i, r in enumerate(ex.map(run_target, jobs), 1):
                results.append(r)
                print('  [%3d/%d] %-14s n=%-5s %s' % (i, len(jobs), r['target'],
                      r.get('n', '?'), r.get('error', 'ok')), flush=True)
    else:
        for i, j in enumerate(jobs, 1):
            r = run_target(j)
            results.append(r)
            print('  [%3d/%d] %-14s n=%-5s %s' % (i, len(jobs), r['target'],
                  r.get('n', '?'), r.get('error', 'ok')), flush=True)

    good = [r for r in results if 'error' not in r]
    report(good, dropped, a, seeds)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({'prereg': 'experiments/PREREG_g7_crosstarget.md',
               'config': {'folds': a.folds, 'seeds': seeds, 'min_mols': a.min_mols,
                          'w_grid': list(W_GRID), 'emb': os.path.basename(EMB)},
               'n_targets': len(good), 'dropped_below_threshold': dropped,
               'targets': good}, open(a.out, 'w'), indent=1)
    print('\nwrote %s' % a.out)
    return 0


def report(res, dropped, a, seeds):
    def mae(r, split, arm):
        for row in r['summary'].get(split, []):
            if row['arm'] == arm:
                return row['mae']
        return float('nan')

    arms = ['A ridge/morgan', 'B ridge/morgan+g7', 'C ridge/g7', 'D ridge/morgan+g7shuf',
            'E krr/fp_multikernel', 'F krr/fp+g7', 'G krr/fp+g7shuf', 'H trivial']
    for split in ('random', 'scaffold'):
        if not any(split in r['summary'] for r in res):
            continue
        print('\n' + '=' * 96)
        print('SPLIT: %s   |   %d targets, %d folds x %d seeds   |   PRIMARY: random, MAE'
              % (split, len(res), a.folds, len(seeds)))
        print('=' * 96)
        print('%-26s %8s %8s %8s' % ('arm', 'meanMAE', 'meanR2', 'meanSpr'))
        for arm in arms:
            v = [mae(r, split, arm) for r in res]
            r2 = [next((x['r2'] for x in r['summary'].get(split, []) if x['arm'] == arm),
                       np.nan) for r in res]
            sp = [next((x['spearman'] for x in r['summary'].get(split, []) if x['arm'] == arm),
                       np.nan) for r in res]
            print('%-26s %8.4f %8.4f %8.4f' % (arm, np.nanmean(v), np.nanmean(r2), np.nanmean(sp)))

        print('\n-- PRIMARY ENDPOINT (MAE reduction; positive = the g7 arm is better) --')
        tests = [('H1  B vs A  (ridge: morgan+g7 - morgan)', 'A ridge/morgan', 'B ridge/morgan+g7'),
                 ('H2  F vs E  (krr: multikernel+g7 - multikernel)', 'E krr/fp_multikernel',
                  'F krr/fp+g7'),
                 ('    C vs A  (g7 alone vs morgan)', 'A ridge/morgan', 'C ridge/g7'),
                 ('NULL D vs A (shuffled g7 - MUST NOT WIN)', 'A ridge/morgan',
                  'D ridge/morgan+g7shuf'),
                 ('NULL G vs E (shuffled g7 kernel - MUST NOT WIN)', 'E krr/fp_multikernel',
                  'G krr/fp+g7shuf')]
        for name, base, arm in tests:
            d = [mae(r, split, base) - mae(r, split, arm) for r in res]
            s = sign_test(d)
            print('%-50s %2d/%-3d  mean %+0.4f  CI[%+0.4f,%+0.4f]  binom p=%.4g  wilcoxon p=%.4g'
                  % (name, s['wins'], s['n'] - s['n_ties'], s['mean_delta'],
                     s.get('mean_ci95', [np.nan, np.nan])[0],
                     s.get('mean_ci95', [np.nan, np.nan])[1], s['binomial_p'], s['wilcoxon_p']))

    print('\n-- BLEND WEIGHT the LOO selector chose for arm F (random split) --')
    wz = [r['w_selected_zero_frac'] for r in res if r.get('w_selected_zero_frac') is not None]
    wm = [r['w_selected_mean'] for r in res if r.get('w_selected_mean') is not None]
    if wz:
        print('   mean w = %.4f | folds where the selector chose w=0 (declined g7): %.1f%%'
              % (float(np.mean(wm)), 100 * float(np.mean(wz))))

    print('\n-- MECHANISM: does the gain depend on series density? --')
    from scipy.stats import spearmanr, pearsonr
    dens = np.array([r['density'] for r in res if r.get('density') is not None])
    for name, base, arm in (('H1 gain', 'A ridge/morgan', 'B ridge/morgan+g7'),
                            ('H2 gain', 'E krr/fp_multikernel', 'F krr/fp+g7')):
        g = np.array([mae(r, 'random', base) - mae(r, 'random', arm)
                      for r in res if r.get('density') is not None])
        ok = np.isfinite(g) & np.isfinite(dens)
        if ok.sum() > 5:
            print('   %s vs density: spearman %+0.3f (p=%.3g) | pearson %+0.3f'
                  % (name, spearmanr(dens[ok], g[ok]).correlation,
                     spearmanr(dens[ok], g[ok]).pvalue, pearsonr(dens[ok], g[ok])[0]))
    n_arr = np.array([r['n'] for r in res if r.get('density') is not None])
    for name, base, arm in (('H1 gain', 'A ridge/morgan', 'B ridge/morgan+g7'),):
        g = np.array([mae(r, 'random', base) - mae(r, 'random', arm)
                      for r in res if r.get('density') is not None])
        ok = np.isfinite(g)
        print('   %s vs n_molecules: spearman %+0.3f' % (name, spearmanr(n_arr[ok], g[ok]).correlation))

    print('\n-- PER TARGET (random split) --')
    print('%-14s %6s %7s %8s %8s %8s %8s %8s'
          % ('target', 'n', 'dens', 'A morgan', 'd(B-A)', 'E krr', 'd(F-E)', 'trivial'))
    for r in sorted(res, key=lambda x: -x['n']):
        print('%-14s %6d %7s %8.4f %+8.4f %8.4f %+8.4f %8.4f'
              % (r['target'], r['n'],
                 ('%.3f' % r['density']) if r.get('density') is not None else '-',
                 mae(r, 'random', 'A ridge/morgan'),
                 mae(r, 'random', 'A ridge/morgan') - mae(r, 'random', 'B ridge/morgan+g7'),
                 mae(r, 'random', 'E krr/fp_multikernel'),
                 mae(r, 'random', 'E krr/fp_multikernel') - mae(r, 'random', 'F krr/fp+g7'),
                 mae(r, 'random', 'H trivial')))


if __name__ == '__main__':
    raise SystemExit(main())
