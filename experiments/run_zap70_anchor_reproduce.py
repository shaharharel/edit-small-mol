#!/usr/bin/env python3
"""Reproduce `results/paper_evaluation/zap70_film_anchor_absolute_10fold.json` and find out
whether its headline (MAE 0.469 +/- 0.056, Spearman 0.799, R2 0.617) is real.

    python experiments/run_zap70_anchor_reproduce.py --folds 10

WHY THIS SCRIPT EXISTS. That JSON claims "FiLMDelta + Kinase PT (anchor-based absolute)" on 280
ZAP70 molecules, 10 folds, with the estimator
    pred_abs(j) = mean_i( y_i + predicted_delta(i -> j) )   over all train molecules i.
It is the best ZAP70 absolute number in the repo and the one every later result is compared to.
The script that produced it is NOT in the repo and NOT in git history (the results/ tree is
untracked), so the number cannot be audited by reading code -- only by rebuilding it.

THE REASON TO SUSPECT IT. `experiments/exp5b_zap70_full_eval.py` runs what is nominally the same
method -- FiLMDelta, kinase pretraining, molecule-disjoint folds, the same anchor estimator, same
anchor aggregation -- and reports absolute MAE 0.744 +/- 0.149, not 0.469. The two runs also
disagree in a way that is diagnostic rather than merely different:

    run                      delta MAE   absolute MAE
    march (this JSON)          0.696        0.469
    exp5b (strict, june)       0.596        0.744

The March run has the WORSE delta model and the BETTER absolute readout. Those two facts cannot
both come from the delta model being good, because the absolute prediction is a sum of delta
predictions. Something is feeding the absolute estimator information the delta eval does not see.

The candidate is the pair filter. A molecule-level k-fold leaves three defensible-looking choices
for which ZAP70 pairs to train on, and they differ only in how they treat a pair with ONE leg in
the test fold:

  strict      train on pairs with NEITHER mol in the test fold.   (exp5b's rule; asserted disjoint)
  one_leg     train on pairs with AT MOST one mol in the test fold -- i.e. keep the half-in pairs.
  all_pairs   train on every ZAP70 pair, including the test-only pairs.

`one_leg` looks innocent -- the test PAIRS are still both-molecules-new, so the delta metric stays
honest -- but a half-in pair carries `value_a`/`value_b`, so the test molecule's own measured pIC50
enters the delta training targets. The anchor estimator then reads that memorised label back out.
`all_pairs` is the same leak, maximal. If the March number is a leak, `one_leg` or `all_pairs`
should land near 0.469 while `strict` lands near exp5b's 0.744.

ARMS. Every arm is FiLMDelta + kinase pretraining, identical hyperparameters, identical folds, so
the pair filter is the only thing that moves. Two reference arms are included because an absolute
number is meaningless without them:

  trivial          predict the train-fold mean pIC50 for every test molecule. The floor. An
                   absolute MAE that does not beat this is not a model.
  direct_absolute  Morgan FP -> pIC50 MLP, kinase-pretrained, no deltas and no anchors at all.
                   exp5b found this BEATS anchored FiLMDelta (0.529 vs 0.744), which matters for
                   interpreting whatever the anchor arms do.

Model code, the anchor estimator, the kinase pretraining and the Morgan cache are all imported
from exp5b_zap70_full_eval.py rather than re-written, so a discrepancy between this script and
exp5b cannot come from a reimplementation difference.

OUTPUT: results/paper_evaluation/zap70_anchor_reproduce.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'experiments'))

# Reuse exp5b wholesale: same FiLMDelta wrapper, same anchor estimator, same pretraining, same
# Morgan settings. Importing only binds module-level constants and defs; main() is guarded.
import exp5b_zap70_full_eval as E5  # noqa: E402

RESULTS_DIR = PROJECT_ROOT / 'results' / 'paper_evaluation'
OUT_JSON = RESULTS_DIR / 'zap70_anchor_reproduce.json'
TARGET_JSON = RESULTS_DIR / 'zap70_film_anchor_absolute_10fold.json'

# The claim being audited.
CLAIM = {'mae': 0.4694, 'mae_std': 0.0560, 'spearman': 0.7994, 'r2': 0.6168}

PAIR_FILTERS = ('strict', 'one_leg', 'all_pairs')


def load_pairs():
    """ZAP70 within-assay MMP pairs -- the delta training data."""
    df = pd.read_csv(E5.ZAP70_PAIRS)
    return df


def load_kinase(max_pairs):
    df = pd.read_csv(E5.KINASE_PAIRS)
    if len(df) > max_pairs:
        df = df.sample(n=max_pairs, random_state=0).reset_index(drop=True)
    return df


def molecule_table(pairs):
    """One row per molecule with its mean pIC50 -- the anchor values and the absolute labels.

    Taken from the pair file rather than molecule_pIC50_minimal.csv so that every molecule is one
    the delta model could in principle have an anchor for. This yields 257 molecules; the JSON
    being audited says 280, which is the molecule-level ZAP70 count including molecules that
    participate in no MMP pair. Those 23 extra molecules cannot change a 0.47-vs-0.74 gap.
    """
    return E5.collect_endpoint_table(pairs).rename(columns={'value': 'true_value'})


def folds_over_molecules(mol_ids, k, seed):
    rng = np.random.RandomState(seed)
    ids = sorted(mol_ids)
    perm = rng.permutation(len(ids))
    return [set(ids[i] for i in part) for part in np.array_split(perm, k)]


def select_train_pairs(pairs, test_mols, how):
    """The one knob. `test_mols` is the held-out molecule id set for this fold."""
    in_a = pairs['mol_a_id'].isin(test_mols)
    in_b = pairs['mol_b_id'].isin(test_mols)
    if how == 'strict':
        keep = ~in_a & ~in_b            # neither leg held out
    elif how == 'one_leg':
        keep = ~(in_a & in_b)           # drop only the pairs entirely inside the test fold
    elif how == 'all_pairs':
        keep = pd.Series(True, index=pairs.index)
    else:
        raise ValueError(how)
    return pairs[keep].reset_index(drop=True)


def abs_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    spr = scipy_stats.spearmanr(y_true, y_pred).correlation if len(y_true) > 2 else float('nan')
    return {'n': int(len(y_true)),
            'mae': float(np.mean(np.abs(y_true - y_pred))),
            'r2': float(1 - ss_res / ss_tot) if ss_tot > 0 else float('nan'),
            'spearman': float(spr) if spr is not None and not np.isnan(spr) else float('nan')}


def stack(pairs, fp_cache):
    A = np.stack([fp_cache[s] for s in pairs['mol_a']]).astype(np.float32)
    B = np.stack([fp_cache[s] for s in pairs['mol_b']]).astype(np.float32)
    d = pairs['delta'].values.astype(np.float32)
    return A, B, d


def run_anchor_arm(pairs, mols, test_mols, fp_cache, how, pre_state, seed):
    """FiLMDelta (+ kinase PT) trained under pair filter `how`, read out through anchors."""
    train_pairs = select_train_pairs(pairs, test_mols, how)
    test_tbl = mols[mols['mol_id'].isin(test_mols)].reset_index(drop=True)
    # Anchors are always the TRAIN molecules with their known labels; the leak under test is in
    # the delta training data, not in the anchor pool.
    anchors = mols[~mols['mol_id'].isin(test_mols)].rename(
        columns={'true_value': 'value'})[['mol_id', 'smiles', 'value']].reset_index(drop=True)

    # 10% of train pairs held out for early stopping.
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(train_pairs))
    n_val = max(1, int(0.1 * len(idx)))
    tr = train_pairs.iloc[idx[n_val:]].reset_index(drop=True)
    va = train_pairs.iloc[idx[:n_val]].reset_index(drop=True)

    A, B, d = stack(tr, fp_cache)
    Av, Bv, dv = stack(va, fp_cache)
    w = E5.FiLMDeltaWrapper()
    w.fit(A, B, d, Av, Bv, dv, pretrained_state=pre_state)

    y_true, y_pred, _ = E5.anchor_based_absolute_preds(
        w.predict_delta, anchors, test_tbl, fp_cache)
    m = abs_metrics(y_true, y_pred)
    m['n_train_pairs'] = int(len(train_pairs))
    m['n_anchors'] = int(len(anchors))
    # How many test molecules the delta model was actually trained on -- the leak, counted.
    seen = set(train_pairs['mol_a_id']).union(train_pairs['mol_b_id']) & set(test_mols)
    m['n_test_mols_seen_in_training'] = int(len(seen))
    return m


def run_direct_absolute(pairs, mols, test_mols, fp_cache, pre_state, seed):
    """Morgan FP -> pIC50, kinase-pretrained. No deltas, no anchors."""
    train_pairs = select_train_pairs(pairs, test_mols, 'strict')
    tr_tbl = mols[~mols['mol_id'].isin(test_mols)]
    te_tbl = mols[mols['mol_id'].isin(test_mols)]
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(tr_tbl))
    n_val = max(1, int(0.1 * len(idx)))
    fit_tbl = tr_tbl.iloc[idx[n_val:]]
    val_tbl = tr_tbl.iloc[idx[:n_val]]

    import torch
    from torch.utils.data import DataLoader, TensorDataset
    X = lambda t: np.stack([fp_cache[s] for s in t['smiles']]).astype(np.float32)  # noqa: E731
    y = lambda t: t['true_value'].values.astype(np.float32)                        # noqa: E731

    m = E5.DirectAbsoluteMLP(E5.N_BITS, E5.HIDDEN_DIMS, E5.DROPOUT)
    if pre_state is not None:
        m.load_state_dict(pre_state)
    ld = DataLoader(TensorDataset(torch.from_numpy(X(fit_tbl)), torch.from_numpy(y(fit_tbl))),
                    batch_size=E5.BATCH_SIZE, shuffle=True)
    vld = DataLoader(TensorDataset(torch.from_numpy(X(val_tbl)), torch.from_numpy(y(val_tbl))),
                     batch_size=E5.BATCH_SIZE, shuffle=False)

    def fwd(model, batch):
        xb, yb = batch
        return model(xb), yb

    m = E5._train_loop(m, ld, vld, E5.FINETUNE_LR, E5.MAX_EPOCHS,
                       patience=E5.PATIENCE, forward_fn=fwd)
    m.eval()
    with torch.no_grad():
        pred = m(torch.from_numpy(X(te_tbl))).numpy().ravel()
    out = abs_metrics(y(te_tbl), pred)
    out['n_train_pairs'] = int(len(train_pairs))
    return out


def summarise(folds):
    ks = ('mae', 'r2', 'spearman')
    out = {}
    for k in ks:
        v = np.array([f[k] for f in folds], dtype=float)
        v = v[~np.isnan(v)]
        out[k + '_mean'] = float(np.mean(v)) if len(v) else float('nan')
        out[k + '_std'] = float(np.std(v)) if len(v) else float('nan')
    out['n_folds'] = len(folds)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-kinase-pairs', type=int, default=E5.MAX_KINASE_PAIRS)
    ap.add_argument('--arms', default=','.join(PAIR_FILTERS) + ',trivial,direct_absolute')
    ap.add_argument('--no-pretrain', action='store_true')
    ap.add_argument('--out', default=str(OUT_JSON))
    a = ap.parse_args()
    arms = [s for s in a.arms.split(',') if s]

    pairs = load_pairs()
    mols = molecule_table(pairs)
    kinase = load_kinase(a.max_kinase_pairs)
    print('ZAP70 pairs %d, molecules %d; kinase pretrain pairs %d (%d targets)'
          % (len(pairs), len(mols), len(kinase),
             kinase['target_chembl_id'].nunique() if 'target_chembl_id' in kinase else -1),
          flush=True)
    print('auditing claim: MAE %.4f +/- %.4f, Spearman %.4f, R2 %.4f  (%s)'
          % (CLAIM['mae'], CLAIM['mae_std'], CLAIM['spearman'], CLAIM['r2'], TARGET_JSON.name),
          flush=True)

    fp_cache = E5.build_fp_cache(
        list(pairs['mol_a']) + list(pairs['mol_b'])
        + list(kinase['mol_a']) + list(kinase['mol_b']))
    print('morgan cache: %d molecules' % len(fp_cache), flush=True)

    pre_delta = pre_abs = None
    if not a.no_pretrain:
        pre_delta = E5.kinase_pretrain_state(E5.FiLMDeltaWrapper, kinase, fp_cache)
        if 'direct_absolute' in arms:
            pre_abs = E5.kinase_pretrain_state(E5.DirectAbsoluteWrapper, kinase, fp_cache)

    folds = folds_over_molecules(set(mols['mol_id']), a.folds, a.seed)
    results = {arm: [] for arm in arms}

    for fi, test_mols in enumerate(folds):
        t0 = time.time()
        line = ['fold %d/%d (n_test=%d)' % (fi + 1, len(folds), len(test_mols))]
        for arm in arms:
            if arm == 'trivial':
                tr = mols[~mols['mol_id'].isin(test_mols)]['true_value'].values
                te = mols[mols['mol_id'].isin(test_mols)]['true_value'].values
                m = abs_metrics(te, np.full(len(te), float(np.mean(tr))))
            elif arm == 'direct_absolute':
                m = run_direct_absolute(pairs, mols, test_mols, fp_cache, pre_abs, a.seed + fi)
            else:
                m = run_anchor_arm(pairs, mols, test_mols, fp_cache, arm, pre_delta, a.seed + fi)
            results[arm].append(m)
            line.append('%s mae %.4f' % (arm, m['mae']))
        print('  '.join(line) + '  [%.0fs]' % (time.time() - t0), flush=True)

    print('\n%-18s %8s %8s %8s %8s   %s' % ('arm', 'MAE', '+/-', 'R2', 'Spr', 'note'))
    summary = {}
    for arm in arms:
        s = summarise(results[arm])
        summary[arm] = s
        seen = [f.get('n_test_mols_seen_in_training', 0) for f in results[arm]]
        note = ('%d/%d test mols in train pairs' % (int(np.mean(seen)), len(results[arm][0]) and
                                                    results[arm][0]['n'])) if any(seen) else ''
        print('%-18s %8.4f %8.4f %8.4f %8.4f   %s'
              % (arm, s['mae_mean'], s['mae_std'], s['r2_mean'], s['spearman_mean'], note))
    print('%-18s %8.4f %8.4f %8.4f %8.4f   <-- the claim being audited'
          % ('CLAIM(march)', CLAIM['mae'], CLAIM['mae_std'], CLAIM['r2'], CLAIM['spearman']))

    payload = {'claim': CLAIM, 'claim_source': TARGET_JSON.name,
               'config': {'folds': a.folds, 'seed': a.seed, 'arms': arms,
                          'pretrain': not a.no_pretrain,
                          'n_zap70_pairs': int(len(pairs)), 'n_molecules': int(len(mols)),
                          'n_kinase_pairs': int(len(kinase))},
               'summary': summary, 'folds': results}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(payload, open(a.out, 'w'), indent=1)
    print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
