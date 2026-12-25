#!/usr/bin/env python3
"""Morgan + g7 -> pIC50 directly: no deltas, no anchors, optional kinase pretraining.

    python experiments/run_zap70_direct_absolute.py --emb <g7.npz>
    python experiments/run_zap70_direct_absolute.py --emb <g7.npz> --reps morgan,morgan+g7 --seeds 3

WHY THIS ARM. `run_zap70_anchor_reproduce.py` showed the anchored FiLMDelta estimator does not earn
its complexity on ZAP70: honest anchored MAE 0.7233, while `direct_absolute` -- a plain Morgan ->
pIC50 MLP with kinase pretraining and no deltas at all -- reached 0.5942 against a 0.8929 trivial
floor. exp5b found the same ordering independently (0.529 vs 0.744). Meanwhile the frozen
ChemDFM-14B embedding is complementary to Morgan in the absolute frame on 7/7 targets
(run_absolute_ic50_probe.py), but that was tested only through RidgeCV, with no pretraining.

This script closes the obvious hole: the two ingredients that each helped were never combined.
Morgan+g7 features, fed to the SAME direct-absolute MLP, with and without kinase pretraining.

WHAT THE PRETRAINING POOL ACTUALLY IS, AND WHY IT IS SMALLER THAN IT LOOKS. `kinase_within_pairs.csv`
has 32,365 pairs but only 3,137 distinct molecules, of which 1,273 currently have a g7 vector (they
are the ones that overlapped the affinity benchmark cut). Embedding the remaining 1,864 needs a 14B
forward pass each and the A100 is terminated, so the g7 pretraining arms use the embedded subset
only. That subset is NOT a random sample of the kinase pool, so the Morgan arm is run BOTH on the
full pool and on the same restricted subset -- otherwise a Morgan-vs-g7 pretraining comparison
would confound representation with pool size. The restricted-pool Morgan arm is the honest
comparator; the full-pool one is there to show what the restriction costs.

LABELS. Default is the 257 pair-derived molecules (median pIC50 per molecule) so the numbers are
directly comparable to the anchor audit and the Ridge probe. `--labels assay_avg` switches to the
280-molecule assay-averaged set from molecule_pIC50_minimal.csv, which is the leading unverified
candidate for the residual gap to the unreproducible March claim -- less label noise can lower MAE
legitimately. Only 257 of those 280 have g7 vectors, so that mode prints the coverage and drops the
rest rather than silently shrinking one arm.

EVERY TABLE CARRIES THE TRIVIAL FLOOR. We previously shipped five arms and a conclusion before
noticing all of them were worse than predicting a constant.

OUTPUT: results/paper_evaluation/zap70_direct_absolute.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'experiments'))

import exp5b_zap70_full_eval as E5  # noqa: E402  DirectAbsoluteMLP, _train_loop, Morgan settings

RESULTS_DIR = os.path.join(ROOT, 'results', 'paper_evaluation')
OUT = os.path.join(RESULTS_DIR, 'zap70_direct_absolute.json')
RAW = os.path.join(ROOT, 'data', 'overlapping_assays', 'molecule_pIC50_minimal.csv')
ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
ZAP70 = 'CHEMBL2803'


# ------------------------------------------------------------------ data

def zap70_labels(mode):
    """(smiles, y) for ZAP70. `pairs` = 257 pair-derived medians; `assay_avg` = 280 assay means."""
    if mode == 'pairs':
        d = pd.read_csv(E5.ZAP70_PAIRS)
        a = d[['mol_a', 'value_a']].rename(columns={'mol_a': 'smiles', 'value_a': 'y'})
        b = d[['mol_b', 'value_b']].rename(columns={'mol_b': 'smiles', 'value_b': 'y'})
        m = pd.concat([a, b], ignore_index=True).dropna(subset=['y'])
        return m.groupby('smiles', as_index=False)['y'].median()
    raw = pd.read_csv(RAW, usecols=['target_chembl_id', 'smiles', 'molecule_chembl_id', 'pIC50'])
    z = raw[raw.target_chembl_id == ZAP70]
    per_mol = z.groupby('molecule_chembl_id').agg(smiles=('smiles', 'first'),
                                                  y=('pIC50', 'mean')).reset_index()
    return per_mol[['smiles', 'y']]


def kinase_mol_labels():
    """(smiles, y) per kinase molecule, from the pair file's endpoint values."""
    k = pd.read_csv(E5.KINASE_PAIRS)
    a = k[['mol_a', 'value_a']].rename(columns={'mol_a': 'smiles', 'value_a': 'y'})
    b = k[['mol_b', 'value_b']].rename(columns={'mol_b': 'smiles', 'value_b': 'y'})
    m = pd.concat([a, b], ignore_index=True).dropna(subset=['y'])
    return m.groupby('smiles', as_index=False)['y'].median()


def features(smiles, rep, g7):
    fp, bad = None, []
    if rep in ('morgan', 'morgan+g7'):
        fp = np.stack([E5.smi_to_morgan(s) for s in smiles]).astype(np.float32)
    if rep == 'morgan':
        return fp
    gm = np.stack([g7[s] for s in smiles]).astype(np.float32)
    return gm if rep == 'g7' else np.hstack([fp, gm])


def folds_by_molecule(n, seed, k):
    idx = np.arange(n)
    np.random.RandomState(seed).shuffle(idx)
    return [idx[i::k] for i in range(k)]


def metrics(y, p):
    from scipy.stats import spearmanr
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    spr = spearmanr(y, p).correlation if len(y) > 2 else float('nan')
    return {'n': int(len(y)), 'mae': float(np.mean(np.abs(y - p))),
            'r2': float(1 - ss_res / ss_tot) if ss_tot > 0 else float('nan'),
            'spearman': float(spr) if spr is not None and not np.isnan(spr) else float('nan')}


# ------------------------------------------------------------------ models

def pretrain_state(Xk, yk, seed):
    """Kinase molecule -> pIC50 pretraining for the direct-absolute MLP."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    rs = np.random.RandomState(seed)
    perm = rs.permutation(len(yk))
    nv = max(50, int(0.1 * len(yk)))
    tr, va = perm[nv:], perm[:nv]
    torch.manual_seed(seed)
    m = E5.DirectAbsoluteMLP(Xk.shape[1], E5.HIDDEN_DIMS, E5.DROPOUT)
    ld = DataLoader(TensorDataset(torch.from_numpy(Xk[tr]), torch.from_numpy(yk[tr])),
                    batch_size=E5.BATCH_SIZE, shuffle=True)
    vld = DataLoader(TensorDataset(torch.from_numpy(Xk[va]), torch.from_numpy(yk[va])),
                     batch_size=E5.BATCH_SIZE, shuffle=False)

    def fwd(model, batch):
        xb, yb = batch
        return model(xb), yb

    m = E5._train_loop(m, ld, vld, E5.PRETRAIN_LR, 60, patience=8, forward_fn=fwd)
    return {k: v.cpu().clone() for k, v in m.state_dict().items()}


def fit_mlp(Xtr, ytr, Xte, seed, state=None):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    rs = np.random.RandomState(seed)
    perm = rs.permutation(len(ytr))
    nv = max(5, int(0.1 * len(ytr)))
    tr, va = perm[nv:], perm[:nv]
    torch.manual_seed(seed)
    m = E5.DirectAbsoluteMLP(Xtr.shape[1], E5.HIDDEN_DIMS, E5.DROPOUT)
    if state is not None:
        m.load_state_dict(state)
    ld = DataLoader(TensorDataset(torch.from_numpy(Xtr[tr]), torch.from_numpy(ytr[tr])),
                    batch_size=E5.BATCH_SIZE, shuffle=True)
    vld = DataLoader(TensorDataset(torch.from_numpy(Xtr[va]), torch.from_numpy(ytr[va])),
                     batch_size=E5.BATCH_SIZE, shuffle=False)

    def fwd(model, batch):
        xb, yb = batch
        return model(xb), yb

    m = E5._train_loop(m, ld, vld, E5.FINETUNE_LR, E5.MAX_EPOCHS,
                       patience=E5.PATIENCE, forward_fn=fwd)
    m.eval()
    with torch.no_grad():
        return m(torch.from_numpy(Xte)).numpy().ravel()


def fit_ridge(Xtr, ytr, Xte):
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    m = RidgeCV(alphas=ALPHAS).fit(sc.transform(Xtr), ytr)
    return m.predict(sc.transform(Xte))


# ------------------------------------------------------------------ driver

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--emb', required=True)
    ap.add_argument('--pool', default='mean', choices=['mean', 'last'])
    ap.add_argument('--reps', default='morgan,g7,morgan+g7')
    ap.add_argument('--labels', default='pairs', choices=['pairs', 'assay_avg'])
    ap.add_argument('--folds', type=int, default=10)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--no-pretrain', action='store_true')
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    reps = [r for r in a.reps.split(',') if r]

    import torch
    torch.backends.mps.is_available = lambda: False  # CPU only, per project policy

    d = np.load(a.emb, allow_pickle=True)
    g7 = {s: v for s, v in zip(d['smiles'], d[a.pool])}

    tab = zap70_labels(a.labels)
    n_all = len(tab)
    need_g7 = any(r != 'morgan' for r in reps)
    if need_g7:
        tab = tab[tab.smiles.isin(g7)].reset_index(drop=True)
    print('ZAP70 labels=%s: %d molecules (%d with g7 vectors, %d dropped)'
          % (a.labels, n_all, len(tab), n_all - len(tab)), flush=True)
    y = tab.y.values.astype(np.float32)

    # Kinase pretraining pools. The g7-embedded subset is not random, so Morgan gets both.
    kin = kinase_mol_labels()
    kin_emb = kin[kin.smiles.isin(g7)].reset_index(drop=True)
    print('kinase pretrain pool: %d molecules total, %d with g7 vectors'
          % (len(kin), len(kin_emb)), flush=True)

    X = {r: features(tab.smiles.tolist(), r, g7) for r in reps}
    for r in reps:
        print('  rep %-12s dim %d' % (r, X[r].shape[1]), flush=True)

    states = {}
    if not a.no_pretrain:
        for r in reps:
            pools = [('restricted', kin_emb)] if r != 'morgan' else \
                    [('restricted', kin_emb), ('full', kin)]
            for pname, pool in pools:
                t0 = time.time()
                Xk = features(pool.smiles.tolist(), r, g7)
                yk = pool.y.values.astype(np.float32)
                states[(r, pname)] = pretrain_state(Xk, yk, 0)
                print('  [pretrain] %s / %s pool n=%d  %.0fs'
                      % (r, pname, len(yk), time.time() - t0), flush=True)

    arms = []
    for r in reps:
        arms.append(('ridge', r, None))
        arms.append(('mlp', r, None))
        if not a.no_pretrain:
            arms.append(('mlp+pt', r, 'restricted'))
            if r == 'morgan':
                arms.append(('mlp+pt_fullpool', r, 'full'))
    acc = {('trivial', '-', None): []}
    for k in arms:
        acc[k] = []

    for seed in range(a.seeds):
        for fi, te in enumerate(folds_by_molecule(len(tab), seed, a.folds)):
            tr = np.setdiff1d(np.arange(len(tab)), te)
            acc[('trivial', '-', None)].append(
                metrics(y[te], np.full(len(te), float(y[tr].mean()))))
            for kind, r, pname in arms:
                Xtr, Xte = X[r][tr], X[r][te]
                if kind == 'ridge':
                    p = fit_ridge(Xtr, y[tr], Xte)
                else:
                    st = states.get((r, pname)) if pname else None
                    p = fit_mlp(Xtr, y[tr], Xte, seed * 100 + fi, st)
                acc[(kind, r, pname)].append(metrics(y[te], p))
        print('seed %d done' % seed, flush=True)

    def agg(k):
        return {m: (float(np.mean([f[m] for f in acc[k] if not np.isnan(f[m])])),
                    float(np.std([f[m] for f in acc[k] if not np.isnan(f[m])])))
                for m in ('mae', 'r2', 'spearman')}

    print('\nZAP70 absolute pIC50, %d folds x %d seeds, molecule-disjoint, labels=%s'
          % (a.folds, a.seeds, a.labels))
    print('%-18s %-12s %16s %8s %8s' % ('model', 'rep', 'MAE +/- sd', 'R2', 'Spr'))
    order = sorted(acc, key=lambda k: agg(k)['mae'][0])
    summary = {}
    for k in order:
        s = agg(k)
        nm = k[0] + ('' if not k[2] else '')
        summary['%s/%s%s' % (k[0], k[1], '' if not k[2] else '')] = {
            'mae': s['mae'][0], 'mae_sd': s['mae'][1],
            'r2': s['r2'][0], 'spearman': s['spearman'][0], 'n_folds': len(acc[k])}
        mark = '   <-- trivial floor' if k[0] == 'trivial' else ''
        print('%-18s %-12s %8.4f %6.4f %8.4f %8.4f%s'
              % (nm, k[1], s['mae'][0], s['mae'][1], s['r2'][0], s['spearman'][0], mark))

    ref = {'anchor_honest': 0.7233, 'anchor_claim_UNREPRODUCIBLE': 0.4694,
           'ridge_morgan_g7_probe': 0.4855}
    print('\nreference: honest anchored FiLMDelta 0.7233 | per-target Ridge probe 0.4855 | '
          'March claim 0.4694 (NOT reproducible)')

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({'config': vars(a), 'n_molecules': int(len(tab)),
               'n_kinase_pool': int(len(kin)), 'n_kinase_pool_embedded': int(len(kin_emb)),
               'reference': ref, 'summary': summary,
               'folds': {'%s/%s/%s' % k: v for k, v in acc.items()}},
              open(a.out, 'w'), indent=1)
    print('wrote %s' % os.path.relpath(a.out, ROOT))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
