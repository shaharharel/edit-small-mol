#!/usr/bin/env python
"""Predicted ZAP70 pIC50 for the section-7 cohort, from two models that are kept separable.

    # model 1 only, CPU, no GPU needed
    python experiments/predict_sec7_ic50.py
    # both models
    python experiments/predict_sec7_ic50.py --emb data/embeddings/pocketpair14k_zap70.npz

THE TWO MODELS, and why both rather than one:

  M1  fp_multikernel   Tanimoto + MinMax over five count fingerprints (Morgan r2, Morgan r3,
                       atom pair, topological torsion, RDKit), averaged, kernel ridge. This is
                       the baseline that BEAT the frozen-LLM representation on 88 targets
                       (`g7_substitutes_not_adds_88targets`) -- doing fingerprints properly was
                       worth 2.7x more than adding the LLM stream. It is CPU-only and is the
                       honest floor any LLM-based number has to clear.

  M2  fp+pp14k         the same multikernel plus a linear kernel on frozen PocketPair-14k
                       embeddings, with the mixing weight chosen on held-out folds and w=0 IN THE
                       GRID so the selector is allowed to decline the embedding entirely. The
                       prior from the absolute-frame work is that LLM+Morgan beats Morgan while
                       the LLM alone does not, so the embedding is only ever added, never used
                       on its own.

THE NULL CONTROL IS NOT OPTIONAL. Whenever --emb is given, an arm with the SAME embedding kernel
built from row-shuffled embeddings is fitted alongside. A 5120-dimensional stream added to a few
hundred molecules can improve a fit by width alone; if the shuffled arm also improves, the real
arm's gain is capacity, not chemistry, and the column must not be reported. This is the control
whose absence produced the ZAP70 MAE 0.469 that had to be retracted.

APPLICABILITY DOMAIN IS REPORTED PER MOLECULE. The training set is 257 ZAP70 molecules; the
section-7 cohort is 124 generated analogues of one of them, and 13 of those change the framework
outright. A kernel model extrapolating outside its domain returns the training mean with a
confident-looking number attached, so every prediction carries `max_tc_to_train` and an
`in_domain` flag, and the report must show them next to the value.

Honest-error accounting: the quoted MAE is from SCAFFOLD-GROUPED cross-validation on the 257, not
from random folds. Random folds on a congeneric series leak the scaffold and flatter the model.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'experiments'))
from run_g7_crosstarget_test import fp_bank, k_minmax, k_tanimoto, murcko  # noqa: E402

ALPHAS = np.logspace(-4, 2, 13)
# The grid ran to 0.50 and the selector CHOSE 0.50 -- an edge selection says nothing about whether
# more embedding weight would help, so the grid now reaches 1.0 (embedding kernel alone). w=0 stays
# in, because the selector must be allowed to decline the embedding entirely.
W_GRID = (0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.85, 1.0)
ZAP70 = os.path.join(ROOT, 'data/affinity_bench/zap70_pairs.csv')
SEC7 = os.path.join(ROOT, 'data/tier4_scored/sec7_145_working.csv')
OUT = os.path.join(ROOT, 'results/paper_evaluation/sec7_ic50_predictions.csv')


def load_train():
    """One pIC50 per molecule, averaged over the assays it appears in."""
    d = pd.read_csv(ZAP70)
    a = d[['mol_a', 'value_a']].rename(columns={'mol_a': 'smiles', 'value_a': 'y'})
    b = d[['mol_b', 'value_b']].rename(columns={'mol_b': 'smiles', 'value_b': 'y'})
    m = pd.concat([a, b]).dropna()
    g = m.groupby('smiles', as_index=False).y.mean()
    return g['smiles'].tolist(), g['y'].to_numpy(float)


def load_targets():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    df = pd.read_csv(SEC7, low_memory=False)
    seen, rows = set(), []
    for _, r in df.iterrows():
        m = Chem.MolFromSmiles(str(r['smiles'])) if pd.notna(r.get('smiles')) else None
        if m is None:
            continue
        can = Chem.MolToSmiles(m)
        if can in seen:
            continue
        seen.add(can)
        rows.append({'row_id': r.get('row_id'), 'smiles': can})
    return pd.DataFrame(rows)


def multikernel(smiles):
    """Mean of Tanimoto and MinMax kernels over the five fingerprints, on the UNION of molecules.

    Both kernels are exact functions of the two molecules' vectors, so computing them over
    train+test together and slicing is identical to computing them pairwise -- no information
    crosses from test labels, only from test structures, which is what a kernel method is.
    """
    bank = fp_bank(smiles)
    Ks = []
    for X in bank.values():
        Ks.append(k_tanimoto(X))
        Ks.append(k_minmax(X))
    return np.mean(Ks, axis=0)


def krr_fit_predict(K, y, idx_tr, idx_te, alpha):
    Ktr = K[np.ix_(idx_tr, idx_tr)]
    Kte = K[np.ix_(idx_te, idx_tr)]
    mu = y[idx_tr].mean()
    n = len(idx_tr)
    coef = np.linalg.solve(Ktr + alpha * np.eye(n), y[idx_tr] - mu)
    return Kte @ coef + mu


def grouped_cv(K, y, groups, alpha, n_folds=5, seed=0):
    """Scaffold-grouped CV predictions for every training molecule."""
    uniq = np.array(sorted(set(groups)))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    fold_of = {g: i % n_folds for i, g in enumerate(uniq)}
    f = np.array([fold_of[g] for g in groups])
    pred = np.zeros(len(y))
    for k in range(n_folds):
        te = np.where(f == k)[0]
        tr = np.where(f != k)[0]
        if len(te) == 0 or len(tr) < 5:
            pred[te] = y[tr].mean() if len(tr) else y.mean()
            continue
        pred[te] = krr_fit_predict(K, y, tr, te, alpha)
    return pred


def score(y, p):
    return (float(np.mean(np.abs(y - p))),
            float(np.sqrt(np.mean((y - p) ** 2))),
            float(stats.spearmanr(y, p).statistic))


def select_alpha(K, y, groups, name):
    best = None
    for a in ALPHAS:
        mae = score(y, grouped_cv(K, y, groups, a))[0]
        if best is None or mae < best[1]:
            best = (a, mae)
    print('  %-18s alpha=%.4g  grouped-CV MAE %.3f' % (name, best[0], best[1]))
    return best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--emb', default=None,
                    help='npz from embed_mols_g7.py (keys: smiles, mean, last)')
    ap.add_argument('--emb-key', dest='emb_key', default='mean', choices=['mean', 'last', 'emb'],
                    help='which pooling to use; embed_mols_g7.py writes both mean and last')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()

    tr_smi, y = load_train()
    te = load_targets()
    print('train: %d ZAP70 molecules, pIC50 %.2f-%.2f (median %.2f)'
          % (len(tr_smi), y.min(), y.max(), np.median(y)))
    print('predict: %d distinct section-7 molecules' % len(te))

    allsmi = tr_smi + te['smiles'].tolist()
    ntr = len(tr_smi)
    idx_tr = np.arange(ntr)
    idx_te = np.arange(ntr, len(allsmi))
    groups = murcko(tr_smi)
    print('train scaffolds: %d distinct Murcko' % len(set(groups)))

    K_fp = multikernel(allsmi)
    print('\nmodel selection (scaffold-grouped CV on the 257):')
    a_fp = select_alpha(K_fp[np.ix_(range(ntr), range(ntr))] if False else K_fp, y, groups,
                        'M1 fp_multikernel')
    p_fp = grouped_cv(K_fp, y, groups, a_fp, a.folds, a.seed)
    m1 = score(y, p_fp)
    te['pIC50_pred_fp_multikernel'] = krr_fit_predict(K_fp, y, idx_tr, idx_te, a_fp)

    # applicability domain: nearest training neighbour in the same kernel the model uses
    sim_te_tr = K_fp[np.ix_(idx_te, idx_tr)]
    te['max_tc_to_train'] = sim_te_tr.max(axis=1)
    te['nearest_train_smiles'] = [tr_smi[i] for i in sim_te_tr.argmax(axis=1)]
    te['nearest_train_pIC50'] = [y[i] for i in sim_te_tr.argmax(axis=1)]
    thr = float(np.percentile(K_fp[np.ix_(idx_tr, idx_tr)][~np.eye(ntr, dtype=bool)], 95))
    te['in_domain'] = te['max_tc_to_train'] >= thr
    print('\nM1  MAE %.3f  RMSE %.3f  Spearman %.3f   (scaffold-grouped CV, n=%d)'
          % (m1[0], m1[1], m1[2], ntr))
    print('    in-domain threshold (p95 of train-train similarity) = %.3f' % thr)
    print('    section-7 molecules in domain: %d/%d' % (int(te['in_domain'].sum()), len(te)))

    results = {'M1_fp_multikernel': {'alpha': float(a_fp), 'mae': m1[0], 'rmse': m1[1],
                                     'spearman': m1[2], 'n_train': ntr}}

    if a.emb:
        z = np.load(a.emb, allow_pickle=True)
        key = a.emb_key if a.emb_key in z.files else ('mean' if 'mean' in z.files else 'emb')
        emb_map = {str(s): v for s, v in zip(z['smiles'], z[key])}
        if 'meta' in z.files:
            import json as _j
            print('  embedding provenance: %s' % _j.loads(str(z['meta'])))
        miss = [s for s in allsmi if s not in emb_map]
        if miss:
            print('\nREFUSING the M2 arm: %d of %d molecules have no embedding, e.g. %r'
                  % (len(miss), len(allsmi), miss[0][:60]))
        else:
            E = np.stack([emb_map[s] for s in allsmi]).astype(np.float64)
            E /= np.clip(np.linalg.norm(E, axis=1, keepdims=True), 1e-9, None)
            K_e = E @ E.T
            rng = np.random.default_rng(a.seed)
            perm = rng.permutation(len(allsmi))
            K_shuf = (E[perm] @ E[perm].T)
            print('\nM2: embedding dim %d  (%s)' % (E.shape[1], os.path.basename(a.emb)))
            best = None
            for w in W_GRID:
                Kw = (1 - w) * K_fp + w * K_e
                al = select_alpha(Kw, y, groups, 'M2 w=%.2f' % w)
                mae = score(y, grouped_cv(Kw, y, groups, al, a.folds, a.seed))[0]
                if best is None or mae < best[2]:
                    best = (w, al, mae)
            w, al, _ = best
            p2 = grouped_cv((1 - w) * K_fp + w * K_e, y, groups, al, a.folds, a.seed)
            m2 = score(y, p2)
            pn = grouped_cv((1 - w) * K_fp + w * K_shuf, y, groups, al, a.folds, a.seed)
            mn = score(y, pn)
            print('M2  w=%.2f  MAE %.3f  Spearman %.3f' % (w, m2[0], m2[2]))
            print('NULL (shuffled embedding, same w) MAE %.3f  Spearman %.3f' % (mn[0], mn[2]))
            # Comparing point estimates is not enough: M2 beat M1 by 0.003 MAE and the first
            # version of this line called that REPORTABLE. A paired test on the per-molecule
            # absolute errors puts it at p=0.62 with a bootstrap CI spanning zero, i.e. the two
            # models are indistinguishable. The verdict now requires the difference to survive
            # that test as well as beating the shuffled control.
            e1 = np.abs(y - p_fp)
            e2 = np.abs(y - p2)
            p_pair = float(stats.wilcoxon(e1, e2).pvalue) if not np.allclose(e1, e2) else 1.0
            if m2[0] >= mn[0] - 1e-6:
                verdict = 'NOT REPORTABLE -- the shuffled control does as well'
            elif p_pair >= 0.05:
                verdict = ('INDISTINGUISHABLE FROM M1 -- MAE %+.4f, paired p=%.2f'
                           % (m2[0] - m1[0], p_pair))
            else:
                verdict = 'REPORTABLE -- paired p=%.3g' % p_pair
            print('paired Wilcoxon M2 vs M1 on |error|: p=%.3f' % p_pair)
            print('verdict: %s' % verdict)
            te['pIC50_pred_fp_plus_pp14k'] = krr_fit_predict(
                (1 - w) * K_fp + w * K_e, y, idx_tr, idx_te, al)
            results['M2_fp_plus_pp14k'] = {'w': float(w), 'alpha': float(al), 'mae': m2[0],
                                           'rmse': m2[1], 'spearman': m2[2],
                                           'null_mae': mn[0], 'null_spearman': mn[2],
                                           'verdict': verdict, 'paired_p_vs_M1': p_pair}

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    te.to_csv(a.out, index=False)
    import json
    json.dump(results, open(a.out.replace('.csv', '_models.json'), 'w'), indent=1)
    print('\nwrote %s' % a.out)
    cols = [c for c in te.columns if c.startswith('pIC50_pred')]
    for c in cols:
        v = te[c]
        print('  %-28s median %.2f  range %.2f-%.2f   in-domain median %.2f'
              % (c, v.median(), v.min(), v.max(), te.loc[te['in_domain'], c].median()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
