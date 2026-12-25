#!/usr/bin/env python3
"""Can a frozen LLM representation improve a potency-DELTA head beyond features alone?

    python experiments/run_ic50_head_iteration.py --emb affinity_g7_emb.npz --target btk
    python experiments/run_ic50_head_iteration.py --emb ... --target zap70 --pretrain

THE CLAIM UNDER TEST, in two parts that must not be conflated:
  (architecture) f(before | edit) beats F(after) - F(before) on identical inputs
  (representation) adding a frozen LLM stream beats the fingerprint stream alone

Both are measured with the SAME inputs, folds and seeds, so a win can be attributed. The arms:

    fp / sub            fingerprint only, subtraction baseline          <- the floor
    fp / fusion         fingerprint only, FiLM edit-conditioned head    <- architecture effect
    fp+llm / sub        both streams, subtraction                       <- representation, no arch
    fp+llm / fusion     both streams, gated fusion head                 <- the proposed model
    llm / fusion        LLM only                                        <- what the LLM alone holds

WHY A GATE RATHER THAN A CONCATENATION. With 5120 LLM dimensions against a few thousand training
pairs, a concatenated model that ignores the LLM is indistinguishable from one that uses it: both
just land near the fingerprint result. The gate reports, per example, how much LLM edit it admitted,
so the representation question gets a direct readout instead of being inferred from a small MAE gap.
A gate that collapses toward 0 while MAE is unchanged is the honest negative result.

SPLITS ARE BY MOLECULE AND THE TEST SET IS BOTH-MOLECULES-NEW. Pairs are quadratic in a molecule
split, so the obvious three-way cut starves the test set -- on ZAP70 a 70/15/15 molecule split left
57 test pairs, which cannot separate two architectures. Molecules are therefore cut two ways:
30% held out, test is every pair internal to that held-out set, validation is carved from the train
PAIRS for early stopping only. Pairs straddling the two molecule sets are dropped, never reassigned.

PRETRAINING. --pretrain fits the same architecture on `pretrain_pairs.csv` (other targets, every
evaluation molecule excluded by SMILES as well as by target) and uses it as the initialisation. It
is reported as a separate column rather than folded in, because a pretrained and a from-scratch
model are different claims.

READ THE PAIRED COLUMN, NOT THE MEANS. All arms see identical folds within a seed, and the
between-seed spread on this data is several times any gap between arms -- Morgan alone ranged
0.59-0.80 MAE over three ZAP70 seeds. The per-seed difference against the floor is the statistic
with power; the script prints the sign pattern and refuses to call a winner when the sign flips.
"""
import argparse
import collections
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.models.predictors.llm_fusion_predictor import (  # noqa: E402
    GatedLLMFusionDelta, SubtractionBaseline, gate_stats)

BENCH = os.path.join(ROOT, 'data', 'affinity_bench')
OUT = os.path.join(ROOT, 'results', 'paper_evaluation', 'ic50_head_iteration.json')

# CPU: CLAUDE.md -- MPS crashes with transformer work after prolonged use
torch.backends.mps.is_available = lambda: False
DEVICE = 'cpu'

ARMS = [
    ('fp / sub', dict(model='sub', use_fp=True, use_llm=False)),
    ('fp / fusion', dict(model='fusion', use_fp=True, use_llm=False)),
    ('fp+llm / sub', dict(model='sub', use_fp=True, use_llm=True)),
    ('fp+llm / fusion', dict(model='fusion', use_fp=True, use_llm=True)),
    ('llm / fusion', dict(model='fusion', use_fp=False, use_llm=True)),
]


def load_pairs(path):
    import pandas as pd
    return pd.read_csv(path)


def morgan_matrix(smiles, n_bits=2048):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    out = {}
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        out[s] = (np.array(gen.GetFingerprint(m), dtype=np.float32) if m is not None
                  else np.zeros(n_bits, dtype=np.float32))
    return out


def molecule_split(df, seed, held=0.3, val_frac=0.1):
    """Held-out molecules; test = pairs with BOTH molecules held out. See the module docstring."""
    rng = np.random.RandomState(seed)
    mols = sorted(set(df['mol_a']) | set(df['mol_b']))
    rng.shuffle(mols)
    hold = set(mols[:int(held * len(mols))])
    in_a, in_b = df['mol_a'].isin(hold), df['mol_b'].isin(hold)
    test = df[in_a & in_b]
    train_all = df[~in_a & ~in_b]
    idx = rng.permutation(len(train_all))
    ncut = max(8, int(val_frac * len(train_all)))
    return (train_all.iloc[idx[ncut:]], train_all.iloc[idx[:ncut]], test,
            {'molecules': len(mols), 'held_out': len(hold),
             'straddling_pairs_dropped': len(df) - len(test) - len(train_all)})


def tensors(df, fp, llm, augment=False):
    """-> (fp_a, fp_b, llm_a, llm_b, y). `augment` appends the reversed pairs with -delta.

    Antisymmetry is a property of the LABEL that none of these networks has structurally, so
    training on both directions is a free constraint rather than extra data -- Phase 3 built the
    same augmentation for FiLMDelta for this reason.
    """
    a = np.stack([fp[s] for s in df['mol_a']])
    b = np.stack([fp[s] for s in df['mol_b']])
    la = np.stack([llm[s] for s in df['mol_a']])
    lb = np.stack([llm[s] for s in df['mol_b']])
    y = df['delta'].values.astype(np.float32)
    if augment:
        a, b, la, lb, y = (np.concatenate([a, b]), np.concatenate([b, a]),
                           np.concatenate([la, lb]), np.concatenate([lb, la]),
                           np.concatenate([y, -y]))
    return tuple(torch.from_numpy(np.ascontiguousarray(x)).float()
                 for x in (a, b, la, lb, y))


def build(spec, fp_dim, llm_dim):
    cls = GatedLLMFusionDelta if spec['model'] == 'fusion' else SubtractionBaseline
    return cls(fp_dim=fp_dim, llm_dim=llm_dim,
               use_fp=spec['use_fp'], use_llm=spec['use_llm']).to(DEVICE)


def fit(model, tr, va, epochs=120, patience=12, lr=1e-3, bs=128, log=None):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.L1Loss()                    # MAE is the reported metric; train the same thing
    dl = DataLoader(TensorDataset(*tr), batch_size=bs, shuffle=True)
    best, best_state, bad = float('inf'), None, 0
    for ep in range(epochs):
        model.train()
        for a, b, la, lb, y in dl:
            opt.zero_grad()
            p, _ = model(a, b, la, lb)
            loss = lossf(p, y)
            loss.backward()
            # the first probe saw a sibling architecture diverge to MAE 3.48 and R2 -1180 on a
            # small split; clipping is cheap and makes a reported number trustworthy
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            p, _ = model(*va[:4])
            v = float(nn.functional.l1_loss(p, va[4]))
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    if log is not None:
        log['epochs_run'] = ep + 1
        log['best_val_mae'] = best
    return model


def evaluate(model, te):
    model.eval()
    with torch.no_grad():
        p, g = model(*te[:4])
    y = te[4].numpy()
    p = p.numpy()
    from scipy.stats import pearsonr, spearmanr
    res = p - y
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {'n': len(y), 'mae': float(np.mean(np.abs(res))),
            'rmse': float(np.sqrt(np.mean(res ** 2))),
            'r2': float(1 - np.sum(res ** 2) / ss_tot) if ss_tot > 1e-9 else 0.0,
            'pearson_r': float(pearsonr(y, p)[0]), 'spearman_r': float(spearmanr(y, p)[0]),
            'gate': gate_stats([g]) if g is not None else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--emb', required=True, help='npz from embed_mols_g7.py')
    ap.add_argument('--target', default='btk', choices=['btk', 'zap70'])
    ap.add_argument('--bench', default=BENCH)
    ap.add_argument('--pool', default='mean', choices=['mean', 'last'])
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--augment', action='store_true', help='train on both edit directions')
    ap.add_argument('--pretrain', action='store_true',
                    help='initialise from a fit on pretrain_pairs.csv (other targets)')
    ap.add_argument('--pretrain-epochs', type=int, default=30)
    ap.add_argument('--arms', default='')
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()

    df = load_pairs(os.path.join(a.bench, '%s_pairs.csv' % a.target))
    pre = load_pairs(os.path.join(a.bench, 'pretrain_pairs.csv')) if a.pretrain else None

    z = np.load(a.emb, allow_pickle=True)
    meta = json.loads(str(z['meta']))
    llm = {s: v for s, v in zip([str(x) for x in z['smiles']], z[a.pool])}
    llm_dim = int(np.asarray(z[a.pool]).shape[1])

    need = sorted(set(df['mol_a']) | set(df['mol_b']))
    if pre is not None:
        need = sorted(set(need) | set(pre['mol_a']) | set(pre['mol_b']))
    missing = [s for s in need if s not in llm]
    assert not missing, ('%d of %d molecules have no LLM embedding (first %s...). Re-run '
                         'embed_mols_g7.py over the full list.'
                         % (len(missing), len(need), missing[0][:40]))
    fp = morgan_matrix(need)
    fp_dim = len(next(iter(fp.values())))

    print('target %s: %d pairs, %d molecules' % (a.target, len(df), len(need)))
    print('llm %s  adapter %s  dim %d  pool %s'
          % (os.path.basename(a.emb), meta.get('adapter'), llm_dim, a.pool))
    if pre is not None:
        print('pretrain pool: %d pairs over %d molecules'
              % (len(pre), len(set(pre['mol_a']) | set(pre['mol_b']))))

    arms = [(n, s) for n, s in ARMS if not a.arms or n in a.arms.split(';')]
    results = collections.defaultdict(list)
    info = None
    for seed in range(a.seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        tr_df, va_df, te_df, info = molecule_split(df, seed)
        if seed == 0:
            print('split: %d molecules, %d held out; train %d / val %d / test %d pairs; '
                  '%d straddling pairs dropped'
                  % (info['molecules'], info['held_out'], len(tr_df), len(va_df), len(te_df),
                     info['straddling_pairs_dropped']))
        tr = tensors(tr_df, fp, llm, augment=a.augment)
        va = tensors(va_df, fp, llm)
        te = tensors(te_df, fp, llm)
        pre_t = tensors(pre, fp, llm, augment=a.augment) if pre is not None else None

        for name, spec in arms:
            t0 = time.time()
            model = build(spec, fp_dim, llm_dim)
            log = {}
            if pre_t is not None:
                # a slice of the pool for early stopping, so pretraining stops on its own signal
                n = len(pre_t[4])
                cut = max(64, n // 20)
                idx = torch.randperm(n)
                pv = tuple(x[idx[:cut]] for x in pre_t)
                pt = tuple(x[idx[cut:]] for x in pre_t)
                fit(model, pt, pv, epochs=a.pretrain_epochs, patience=4, log=log)
                log['pretrained'] = True
            fit(model, tr, va, log=log)
            m = evaluate(model, te)
            m.update(log)
            m['seconds'] = round(time.time() - t0, 1)
            results[name].append(m)
            g = m.get('gate')
            print('  seed %d  %-16s MAE %.4f  Spr %.3f  R2 %+.3f%s  (%ds)'
                  % (seed, name, m['mae'], m['spearman_r'], m['r2'],
                     '' if not g else '  gate %.3f+-%.3f' % (g['mean'], g['sd']),
                     m['seconds']))

    print('\n%-16s %14s %9s %8s' % ('arm', 'MAE', 'Spearman', 'R2'))
    summary = {}
    for name, _ in arms:
        rs = results[name]
        mae = [r['mae'] for r in rs]
        summary[name] = {
            'mae': float(np.mean(mae)), 'mae_sd': float(np.std(mae)),
            'spearman': float(np.mean([r['spearman_r'] for r in rs])),
            'r2': float(np.mean([r['r2'] for r in rs])), 'seeds': len(rs),
            'gate_mean': (float(np.mean([r['gate']['mean'] for r in rs]))
                          if rs[0].get('gate') else None)}
        print('%-16s %.4f±%.3f %8.3f %+8.3f%s'
              % (name, summary[name]['mae'], summary[name]['mae_sd'],
                 summary[name]['spearman'], summary[name]['r2'],
                 '' if summary[name]['gate_mean'] is None
                 else '   gate %.3f' % summary[name]['gate_mean']))

    floor = 'fp / sub'
    if floor in results:
        print('\npaired vs %r, per seed (positive = arm is BETTER)' % floor)
        base = [r['mae'] for r in results[floor]]
        for name, _ in arms:
            if name == floor:
                continue
            d = [b - r['mae'] for b, r in zip(base, results[name])]
            wins = sum(1 for x in d if x > 0)
            verdict = ('CONSISTENT' if wins == len(d) else
                       'CONSISTENTLY WORSE' if wins == 0 else 'SIGN FLIPS -- no signal')
            print('  %-16s %s  mean %+.4f  wins %d/%d  %s'
                  % (name, ' '.join('%+.3f' % x for x in d), float(np.mean(d)), wins, len(d),
                     verdict))
            summary[name]['paired_vs_floor'] = [float(x) for x in d]
            summary[name]['wins_vs_floor'] = wins
            summary[name]['paired_verdict'] = verdict

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    out = a.out.replace('.json', '_%s%s.json' % (a.target, '_pretrained' if a.pretrain else ''))
    json.dump({'target': a.target, 'embedding': a.emb, 'embedding_meta': meta,
               'pool': a.pool, 'augment': a.augment, 'pretrain': bool(a.pretrain),
               'split_info': info, 'summary': summary, 'per_seed': results},
              open(out, 'w'), indent=1)
    print('\nwrote %s' % os.path.relpath(out, ROOT))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
