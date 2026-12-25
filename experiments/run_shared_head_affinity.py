#!/usr/bin/env python3
"""Does a SHARED trunk with a joint bottleneck beat independent per-target heads?

    python experiments/run_shared_head_affinity.py --emb <g7.npz> --rep morgan+g7
    python experiments/run_shared_head_affinity.py --emb <g7.npz> --rep morgan+g7 --balance

THE QUESTION. Every absolute-pIC50 number in `run_absolute_ic50_probe.py` comes from a SEPARATE
Ridge refit inside every fold of every target -- seven independent models that share nothing. That
is a clean comparison of representations but a weak model: whatever is general about affinity
(polarity, size, hinge-binder shape, the fact that a greasy planar heteroaromatic is usually more
potent than a sugar) has to be re-learned from scratch from each target's few hundred molecules.
ZAP70 has 257. If any of that structure is target-independent, one trunk trained on all targets at
once should find it and ZAP70 should be the biggest beneficiary, because it has the least data.

ARCHITECTURE. One shared trunk ending in a narrow bottleneck, then one linear head per target:

    x -> Linear(d, hidden) -> ReLU -> Dropout -> Linear(hidden, bottleneck) -> ReLU
                                                                 |
                                       per-target Linear(bottleneck, 1), one per target

The bottleneck is the whole point and it is deliberately narrow (default 64 against a 7168-d
input). A wide trunk with per-target heads can route each target through its own private subspace
and degenerate into seven independent models wearing a trenchcoat; squeezing everything through 64
units forces the targets to share representation or lose capacity. The per-target head is linear,
so anything nonlinear MUST live in the shared part.

Labels are standardised per target using TRAIN-fold statistics only, and inverted before metrics.
That makes the trunk's job "predict relative affinity" -- the part plausibly shared -- and leaves
each target's absolute scale and spread to its own head and the inverse transform. Without it the
loss is dominated by whichever target happens to have the widest pIC50 range.

LEAKAGE: FOLDS ARE GLOBAL OVER MOLECULES, NOT PER TARGET. A molecule assigned to the test fold is
held out from EVERY target simultaneously. This matters only for the shared arm -- 1,247 of the
7,447 molecules are measured against more than one of these targets, so per-target folds would let
the trunk train on a molecule under EGFR and be tested on it under BTK. The per-target Ridge
baseline is re-run on these same global folds rather than quoted from the earlier per-target run,
so the comparison is like-for-like.

ARMS
  trivial           per-target train-mean. The floor; reported as an arm, never a footnote.
  ridge_pertarget   independent RidgeCV per target (the current best, and the thing to beat).
  shared_trunk      the joint bottleneck above, trained on all targets at once.
  mlp_pertarget     one MLP per target with the SAME trunk shape but no sharing. This is the
                    control that separates "sharing helps" from "a neural net helps" -- without
                    it, a shared_trunk win over Ridge is uninterpretable.

--balance reweights each row by 1/n_target so EGFR (2149 mols) stops outvoting ZAP70 (257) 8:1 in
the shared loss. Both settings are worth running; which wins is not predictable from theory.

OUTPUT: results/paper_evaluation/shared_head_affinity_<rep>.json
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

import run_absolute_ic50_probe as P  # noqa: E402  (mol_table, morgan, load_g7, score)

BENCH = os.path.join(ROOT, 'data', 'affinity_bench')
RESULTS_DIR = os.path.join(ROOT, 'results', 'paper_evaluation')
PAIR_FILES = ('zap70_pairs.csv', 'btk_pairs.csv', 'pretrain_pairs.csv')
ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)


# ------------------------------------------------------------------ data

def load_rows(emb_path, pool, min_mols, rep):
    """(target, molecule, y) table restricted to embedded molecules, plus the feature matrix."""
    g7, _ = P.load_g7(emb_path, pool)
    tab = pd.concat([P.mol_table(os.path.join(BENCH, f)) for f in PAIR_FILES],
                    ignore_index=True)
    tab = tab[tab.smiles.isin(g7.keys())].reset_index(drop=True)
    counts = tab.target_chembl_id.value_counts()
    targets = sorted([t for t, c in counts.items() if c >= min_mols], key=lambda t: -counts[t])
    tab = tab[tab.target_chembl_id.isin(targets)].reset_index(drop=True)

    # One feature row per DISTINCT molecule, shared across targets.
    mols = sorted(set(tab.smiles))
    fp, bad = P.morgan(mols)
    if bad:
        badset = {mols[i] for i in bad}
        mols = [m for m in mols if m not in badset]
        tab = tab[tab.smiles.isin(mols)].reset_index(drop=True)
        fp, _ = P.morgan(mols)
    gm = np.stack([g7[s] for s in mols]).astype(np.float32)
    if rep == 'morgan':
        X = fp
    elif rep == 'g7':
        X = gm
    elif rep == 'morgan+g7':
        X = np.hstack([fp, gm])
    else:
        raise ValueError(rep)
    midx = {s: i for i, s in enumerate(mols)}
    tab['mi'] = [midx[s] for s in tab.smiles]
    tab['ti'] = [targets.index(t) for t in tab.target_chembl_id]
    return tab, X.astype(np.float32), mols, targets


def global_molecule_folds(n_mols, k, seed):
    idx = np.arange(n_mols)
    np.random.RandomState(seed).shuffle(idx)
    return [idx[i::k] for i in range(k)]


# ------------------------------------------------------------------ arms

def fit_ridge_per_target(tab, X, tr_mols, te_mols, targets):
    """Independent RidgeCV per target on the global folds."""
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    out = {}
    tr_set, te_set = set(tr_mols.tolist()), set(te_mols.tolist())
    for ti, t in enumerate(targets):
        sub = tab[tab.ti == ti]
        tr = sub[sub.mi.isin(tr_set)]
        te = sub[sub.mi.isin(te_set)]
        if len(te) < 3 or len(tr) < 20:
            continue
        sc = StandardScaler().fit(X[tr.mi.values])
        m = RidgeCV(alphas=ALPHAS).fit(sc.transform(X[tr.mi.values]), tr.y.values)
        pred = m.predict(sc.transform(X[te.mi.values]))
        out[t] = (te.y.values.astype(float), pred.astype(float))
    return out


def fit_trivial(tab, tr_mols, te_mols, targets):
    out = {}
    tr_set, te_set = set(tr_mols.tolist()), set(te_mols.tolist())
    for ti, t in enumerate(targets):
        sub = tab[tab.ti == ti]
        tr = sub[sub.mi.isin(tr_set)]
        te = sub[sub.mi.isin(te_set)]
        if len(te) < 3 or len(tr) < 20:
            continue
        out[t] = (te.y.values.astype(float),
                  np.full(len(te), float(tr.y.mean())))
    return out


def _trunk(d_in, hidden, bottleneck, dropout):
    import torch.nn as nn
    return nn.Sequential(
        nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(hidden, bottleneck), nn.ReLU())


class SharedNet:
    """Shared trunk + one linear head per target, trained jointly on standardised labels."""

    def __init__(self, d_in, n_targets, hidden, bottleneck, dropout, seed):
        import torch
        import torch.nn as nn
        torch.manual_seed(seed)
        self.trunk = _trunk(d_in, hidden, bottleneck, dropout)
        self.heads = nn.ModuleList([nn.Linear(bottleneck, 1) for _ in range(n_targets)])
        self.params = list(self.trunk.parameters()) + list(self.heads.parameters())

    def forward(self, x, ti):
        import torch
        h = self.trunk(x)
        # One linear head per target: gather each row's own head output.
        w = torch.stack([self.heads[i].weight.squeeze(0) for i in range(len(self.heads))])
        b = torch.stack([self.heads[i].bias.squeeze(0) for i in range(len(self.heads))])
        return (h * w[ti]).sum(-1) + b[ti]

    def train_mode(self, flag):
        self.trunk.train(flag)
        self.heads.train(flag)


def fit_shared(tab, X, tr_mols, te_mols, targets, a, seed):
    """Joint training over all targets; returns per-target (y_true, y_pred) on the test fold."""
    import torch
    import torch.nn as nn
    from sklearn.preprocessing import StandardScaler

    tr_set, te_set = set(tr_mols.tolist()), set(te_mols.tolist())
    tr = tab[tab.mi.isin(tr_set)].reset_index(drop=True)
    te = tab[tab.mi.isin(te_set)].reset_index(drop=True)

    # Feature scaling on TRAIN molecules only.
    sc = StandardScaler().fit(X[np.unique(tr.mi.values)])
    Xs = sc.transform(X).astype(np.float32)

    # Per-target label standardisation from TRAIN rows only.
    stats = {}
    for ti in range(len(targets)):
        v = tr[tr.ti == ti].y.values
        mu = float(v.mean()) if len(v) else 0.0
        sd = float(v.std()) if len(v) > 1 and v.std() > 1e-6 else 1.0
        stats[ti] = (mu, sd)
    ymu = np.array([stats[ti][0] for ti in tr.ti.values], dtype=np.float32)
    ysd = np.array([stats[ti][1] for ti in tr.ti.values], dtype=np.float32)
    yz = (tr.y.values.astype(np.float32) - ymu) / ysd

    # Row weights: uniform, or inverse target size so small targets are not outvoted.
    if a.balance:
        n_per = tr.ti.value_counts().to_dict()
        w = np.array([1.0 / n_per[t] for t in tr.ti.values], dtype=np.float32)
        w = w / w.mean()
    else:
        w = np.ones(len(tr), dtype=np.float32)

    # Validation split for early stopping, stratified by target so no target is absent from it.
    rs = np.random.RandomState(seed)
    is_val = np.zeros(len(tr), dtype=bool)
    for ti in range(len(targets)):
        pos = np.where(tr.ti.values == ti)[0]
        if len(pos) < 10:
            continue
        is_val[rs.choice(pos, max(1, int(0.1 * len(pos))), replace=False)] = True

    xt = torch.from_numpy(Xs[tr.mi.values])
    tt = torch.from_numpy(tr.ti.values.astype(np.int64))
    yt = torch.from_numpy(yz)
    wt = torch.from_numpy(w)
    tri = torch.from_numpy(np.where(~is_val)[0])
    vai = torch.from_numpy(np.where(is_val)[0])

    net = SharedNet(Xs.shape[1], len(targets), a.hidden, a.bottleneck, a.dropout, seed)
    opt = torch.optim.Adam(net.params, lr=a.lr, weight_decay=a.weight_decay)
    best, best_state, bad = float('inf'), None, 0
    g = torch.Generator().manual_seed(seed + 1)

    for ep in range(a.epochs):
        net.train_mode(True)
        for b in tri[torch.randperm(len(tri), generator=g)].split(a.batch):
            opt.zero_grad()
            p = net.forward(xt[b], tt[b])
            loss = (wt[b] * (p - yt[b]) ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.params, 1.0)
            opt.step()
        net.train_mode(False)
        with torch.no_grad():
            vp = net.forward(xt[vai], tt[vai])
            vl = float(((vp - yt[vai]) ** 2).mean())
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = ({k: v.clone() for k, v in net.trunk.state_dict().items()},
                          {k: v.clone() for k, v in net.heads.state_dict().items()})
        else:
            bad += 1
            if bad >= a.patience:
                break
    if best_state is not None:
        net.trunk.load_state_dict(best_state[0])
        net.heads.load_state_dict(best_state[1])

    net.train_mode(False)
    out = {}
    with torch.no_grad():
        for ti, t in enumerate(targets):
            s = te[te.ti == ti]
            if len(s) < 3:
                continue
            p = net.forward(torch.from_numpy(Xs[s.mi.values]),
                            torch.from_numpy(np.full(len(s), ti, dtype=np.int64))).numpy()
            mu, sd = stats[ti]
            out[t] = (s.y.values.astype(float), (p * sd + mu).astype(float))
    return out


def fit_mlp_per_target(tab, X, tr_mols, te_mols, targets, a, seed):
    """Same trunk shape, one model per target, nothing shared. The 'is it just a net?' control."""
    import torch
    import torch.nn as nn
    from sklearn.preprocessing import StandardScaler

    tr_set, te_set = set(tr_mols.tolist()), set(te_mols.tolist())
    out = {}
    for ti, t in enumerate(targets):
        sub = tab[tab.ti == ti]
        tr = sub[sub.mi.isin(tr_set)]
        te = sub[sub.mi.isin(te_set)]
        if len(te) < 3 or len(tr) < 20:
            continue
        sc = StandardScaler().fit(X[tr.mi.values])
        xtr = torch.from_numpy(sc.transform(X[tr.mi.values]).astype(np.float32))
        mu, sd = float(tr.y.mean()), float(tr.y.std() or 1.0)
        ytr = torch.from_numpy(((tr.y.values - mu) / sd).astype(np.float32))

        torch.manual_seed(seed)
        net = nn.Sequential(_trunk(X.shape[1], a.hidden, a.bottleneck, a.dropout),
                            nn.Linear(a.bottleneck, 1))
        opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
        rs = np.random.RandomState(seed)
        perm = rs.permutation(len(ytr))
        nv = max(2, int(0.1 * len(perm)))
        vi = torch.from_numpy(perm[:nv])
        ti_idx = torch.from_numpy(perm[nv:])
        best, best_state, bad = float('inf'), None, 0
        g = torch.Generator().manual_seed(seed + 1)
        for ep in range(a.epochs):
            net.train()
            for b in ti_idx[torch.randperm(len(ti_idx), generator=g)].split(a.batch):
                opt.zero_grad()
                loss = ((net(xtr[b]).squeeze(-1) - ytr[b]) ** 2).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                vl = float(((net(xtr[vi]).squeeze(-1) - ytr[vi]) ** 2).mean())
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= a.patience:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            p = net(torch.from_numpy(
                sc.transform(X[te.mi.values]).astype(np.float32))).squeeze(-1).numpy()
        out[t] = (te.y.values.astype(float), (p * sd + mu).astype(float))
    return out


# ------------------------------------------------------------------ driver

def metrics(y, p):
    from scipy.stats import spearmanr
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    spr = spearmanr(y, p).correlation if len(y) > 2 else float('nan')
    return {'n': int(len(y)), 'mae': float(np.mean(np.abs(y - p))),
            'r2': float(1 - ss_res / ss_tot) if ss_tot > 0 else float('nan'),
            'spearman': float(spr) if spr is not None and not np.isnan(spr) else float('nan')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--emb', required=True)
    ap.add_argument('--pool', default='mean', choices=['mean', 'last'])
    ap.add_argument('--rep', default='morgan+g7', choices=['morgan', 'g7', 'morgan+g7'])
    ap.add_argument('--min-mols', type=int, default=150)
    ap.add_argument('--folds', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--arms', default='trivial,ridge_pertarget,shared_trunk')
    ap.add_argument('--hidden', type=int, default=512)
    ap.add_argument('--bottleneck', type=int, default=64)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight-decay', type=float, default=1e-5)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--patience', type=int, default=30)
    ap.add_argument('--balance', action='store_true')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    arms = [s for s in a.arms.split(',') if s]

    import torch
    torch.backends.mps.is_available = lambda: False  # CPU only, per project policy

    tab, X, mols, targets = load_rows(a.emb, a.pool, a.min_mols, a.rep)
    print('%d targets, %d distinct molecules, %d target-molecule rows, rep=%s dim=%d'
          % (len(targets), len(mols), len(tab), a.rep, X.shape[1]), flush=True)
    multi = tab.groupby('mi').size()
    print('molecules measured against >1 of these targets: %d (why folds are global)'
          % int((multi > 1).sum()), flush=True)
    print('balance=%s bottleneck=%d hidden=%d' % (a.balance, a.bottleneck, a.hidden), flush=True)

    folds = global_molecule_folds(len(mols), a.folds, a.seed)
    acc = {arm: {t: [] for t in targets} for arm in arms}

    for fi, te_mols in enumerate(folds):
        t0 = time.time()
        tr_mols = np.setdiff1d(np.arange(len(mols)), te_mols)
        for arm in arms:
            if arm == 'trivial':
                res = fit_trivial(tab, tr_mols, te_mols, targets)
            elif arm == 'ridge_pertarget':
                res = fit_ridge_per_target(tab, X, tr_mols, te_mols, targets)
            elif arm == 'shared_trunk':
                res = fit_shared(tab, X, tr_mols, te_mols, targets, a, a.seed + fi)
            elif arm == 'mlp_pertarget':
                res = fit_mlp_per_target(tab, X, tr_mols, te_mols, targets, a, a.seed + fi)
            else:
                raise ValueError(arm)
            for t, (y, p) in res.items():
                acc[arm][t].append(metrics(y, p))
        print('fold %d/%d done [%.0fs]' % (fi + 1, len(folds), time.time() - t0), flush=True)

    # ------------------------------------------------ report
    def mean_of(arm, t, k):
        v = [f[k] for f in acc[arm][t] if not np.isnan(f[k])]
        return float(np.mean(v)) if v else float('nan')

    counts = tab.target_chembl_id.value_counts().to_dict()
    print('\nper-target MAE (10 global molecule-disjoint folds)')
    hdr = '%-16s %6s' % ('target', 'n') + ''.join('%18s' % arm for arm in arms)
    print(hdr)
    for t in targets:
        row = '%-16s %6d' % (t, counts[t])
        for arm in arms:
            row += '%18.4f' % mean_of(arm, t, 'mae')
        print(row)

    base = 'ridge_pertarget' if 'ridge_pertarget' in arms else arms[0]
    print('\nvs %s (negative dMAE = better than the per-target Ridge)' % base)
    summary = {}
    for arm in arms:
        d = [mean_of(base, t, 'mae') - mean_of(arm, t, 'mae') for t in targets]
        d = [x for x in d if not np.isnan(x)]
        wins = sum(1 for x in d if x > 0)
        try:
            from scipy.stats import binomtest
            p = binomtest(wins, len(d), 0.5).pvalue
        except Exception:
            p = float('nan')
        summary[arm] = {
            'mae_mean_over_targets': float(np.mean([mean_of(arm, t, 'mae') for t in targets])),
            'r2_mean_over_targets': float(np.mean([mean_of(arm, t, 'r2') for t in targets])),
            'spearman_mean_over_targets': float(
                np.mean([mean_of(arm, t, 'spearman') for t in targets])),
            'beats_base_on': wins, 'n_targets': len(d),
            'mean_improvement_vs_base': float(np.mean(d)), 'binomial_p': float(p),
            'per_target': {t: {k: mean_of(arm, t, k) for k in ('mae', 'r2', 'spearman')}
                           for t in targets}}
        print('  %-16s mean MAE %.4f  beats base on %d/%d  mean gain %+.4f  p=%.4g'
              % (arm, summary[arm]['mae_mean_over_targets'], wins, len(d),
                 summary[arm]['mean_improvement_vs_base'], p))

    zap = 'CHEMBL2803'
    if zap in targets:
        print('\nZAP70 (%s), the first test case:' % zap)
        for arm in arms:
            print('  %-16s MAE %.4f  R2 %.4f  Spr %.4f'
                  % (arm, mean_of(arm, zap, 'mae'), mean_of(arm, zap, 'r2'),
                     mean_of(arm, zap, 'spearman')))

    out = a.out or os.path.join(RESULTS_DIR, 'shared_head_affinity_%s%s.json'
                                % (a.rep.replace('+', '_'), '_balanced' if a.balance else ''))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({'config': vars(a), 'targets': targets,
               'n_molecules': len(mols), 'n_rows': int(len(tab)),
               'summary': summary,
               'folds': {arm: {t: acc[arm][t] for t in targets} for arm in arms}},
              open(out, 'w'), indent=1)
    print('\nwrote %s' % out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
