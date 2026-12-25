#!/usr/bin/env python3
"""Does a frozen 14B chemistry LLM's hidden state beat a fingerprint at a potency DELTA?

    python experiments/run_g7_embedding_probe.py --emb zap70_g7_emb.npz

Four arms on the SAME ZAP70 within-assay pairs, the same split and the same seeds, so the only
thing that moves is the molecule representation handed to FiLMDelta:

    g7              frozen ChemDFM+g7 hidden state alone
    g7+morgan       concatenated with Morgan FP 2048
    g7+pretrained   concatenated with a pretrained SMILES encoder (ChemBERTa-2 / MoLFormer)
    morgan          Morgan FP alone -- the control that says whether the LLM added anything
    dualstream      DualStreamFiLM on Morgan + DRFP + edit features -- the standing best

WHY THE PRIOR IS THAT THE LLM LOSES. Phase 1 of this project ranked embedders on 1.7M pairs and
every pretrained transformer finished behind a fingerprint: Morgan 0.634, ChemBERTa-2 MLM 0.658,
MTR 0.670, MoLFormer-XL 0.691. A decoder LLM's hidden state is another pretrained embedding, and
nothing about next-token training on chemistry text makes it a better basis for a regression on
within-assay deltas. The arms that matter are therefore `g7+morgan` (does the LLM add anything a
fingerprint does not already have) and `morgan` (the honest floor), not `g7` alone.

READ THE CONTROL BEFORE THE RESULT. ZAP70 has 3,001 pairs over 257 molecules. That is small, the
molecules recur across many pairs, and a pair-level random split leaks molecules between train and
test -- this repo measured 71% exact pair duplicates on a random split of the big set. So the split
here is by MOLECULE: every molecule is assigned to one fold, and a pair is used only if both its
molecules are in the same fold. It discards cross-fold pairs on purpose; `--split pair_random` is
available to show how much the leaky number flatters everything.

THE EMBEDDING IS NOT RE-EXTRACTED HERE. It comes from embed_mols_g7.py's npz, which records the
base model, adapter and pooling in its `meta` field; this script prints that provenance so a
reported number can always be traced to the checkpoint that produced it.
"""
import argparse
import collections
import csv
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'experiments'))

PAIRS = os.path.join(ROOT, 'data', 'exp5_zap70_within_assay_pairs.csv')
OUT = os.path.join(ROOT, 'results', 'paper_evaluation', 'g7_embedding_probe.json')


def load_pairs(path):
    csv.field_size_limit(10 ** 7)
    import pandas as pd
    df = pd.read_csv(path)
    # the harness reads these column names; this file is already within-assay only
    df['is_within_assay'] = True
    df['target_chembl_id'] = 'CHEMBL2803'
    return df


def molecule_split(df, seed, held=0.3, val_frac=0.1):
    """BOTH-MOLECULES-NEW test set: hold out molecules, test on pairs internal to the held-out set.

    Pairs are quadratic in the molecule split, which makes the obvious three-way molecule split
    useless here: a 70/15/15 molecule cut leaves 0.15^2 = 2% of pairs in test -- 57 of 3,001, which
    is too few to separate two arms. So molecules are cut just two ways. Test is every pair with
    BOTH molecules held out (~9% of pairs), which is the hard, honest case this repo calls
    "both-mols-new"; validation is carved from the TRAIN pairs and is used only for early stopping,
    so it may share molecules with train. No test molecule is ever seen in training.
    """
    rng = np.random.RandomState(seed)
    mols = sorted(set(df['mol_a']) | set(df['mol_b']))
    rng.shuffle(mols)
    hold = set(mols[:int(held * len(mols))])
    in_a, in_b = df['mol_a'].isin(hold), df['mol_b'].isin(hold)
    test = df[in_a & in_b].copy()
    train_all = df[~in_a & ~in_b].copy()
    # the pairs that straddle the two molecule sets cannot be used either way without leaking
    straddle = len(df) - len(test) - len(train_all)
    idx = rng.permutation(len(train_all))
    ncut = max(3, int(val_frac * len(train_all)))
    val = train_all.iloc[idx[:ncut]].copy()
    train = train_all.iloc[idx[ncut:]].copy()
    return (train, val, test,
            {'molecules': len(mols), 'molecules_held_out': len(hold),
             'pairs_total': len(df), 'pairs_kept': len(test) + len(train_all),
             'pairs_dropped_cross_fold': straddle,
             'test_is_both_mols_new': True})


def pair_random_split(df, seed, frac=(0.7, 0.15)):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(df))
    cut1, cut2 = int(frac[0] * len(df)), int((frac[0] + frac[1]) * len(df))
    g = lambda s: df.iloc[s].copy()
    return (g(idx[:cut1]), g(idx[cut1:cut2]), g(idx[cut2:]),
            {'molecules': len(set(df['mol_a']) | set(df['mol_b'])), 'pairs_total': len(df),
             'pairs_kept': len(df), 'pairs_dropped_cross_fold': 0, 'LEAKY': True})


def morgan_dict(smiles, n_bits=2048):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    out = {}
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        out[s] = (np.array(gen.GetFingerprint(m), dtype=np.float32) if m is not None
                  else np.zeros(n_bits, dtype=np.float32))
    return out, n_bits


def pretrained_dict(smiles, name):
    """A pretrained SMILES encoder -- the same classes Phase 1 ranked.

    Instantiated directly from src.embedding rather than through experiments/model_factory.py:
    that module fails to import (`cannot import name 'PropertyPredictor' from 'src.models'`), a
    pre-existing break unrelated to this probe, and routing through it would make this script
    depend on fixing it.
    """
    if name.startswith('chemberta'):
        from src.embedding.chemberta import ChemBERTaEmbedder
        # 'chemberta2-mlm' / 'chemberta2-mtr' are keys in the class's own DEFAULT_MODELS map
        emb = ChemBERTaEmbedder(model_name=name, device='cpu')
    elif name.startswith('molformer'):
        from src.embedding.molformer import MoLFormerEmbedder
        emb = MoLFormerEmbedder(device='cpu')
    elif name.startswith('unimol'):
        from src.embedding.unimol import UniMolEmbedder
        emb = UniMolEmbedder()
    else:
        raise SystemExit('unknown pretrained encoder %r' % name)
    vecs = np.asarray(emb.encode(list(smiles)), dtype=np.float32)
    assert vecs.shape[0] == len(smiles), 'encoder returned %s for %d molecules' % (
        vecs.shape, len(smiles))
    return {s: vecs[i] for i, s in enumerate(smiles)}, vecs.shape[1]


def cat(dicts, dims):
    keys = set.intersection(*[set(d) for d in dicts])
    out = {k: np.concatenate([d[k] for d in dicts]).astype(np.float32) for k in keys}
    return out, sum(dims)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--emb', required=True, help='npz from embed_mols_g7.py')
    ap.add_argument('--pairs', default=PAIRS)
    ap.add_argument('--pool', default='mean', choices=['mean', 'last'])
    ap.add_argument('--pretrained', default='chemberta2-mlm',
                    help='pretrained SMILES encoder for the third arm')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--split', default='molecule', choices=['molecule', 'pair_random'])
    ap.add_argument('--arms', default='morgan,g7,g7+morgan,g7+pretrained,dualstream')
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()

    # CPU only: CLAUDE.md -- MPS crashes with transformer embedders after prolonged use
    import torch
    torch.backends.mps.is_available = lambda: False
    import run_paper_evaluation as rpe

    df = load_pairs(a.pairs)
    smiles = sorted(set(df['mol_a']) | set(df['mol_b']))

    z = np.load(a.emb, allow_pickle=True)
    meta = json.loads(str(z['meta']))
    g7 = {s: v for s, v in zip([str(x) for x in z['smiles']], z[a.pool])}
    g7_dim = int(np.asarray(z[a.pool]).shape[1])
    missing = [s for s in smiles if s not in g7]
    print('embedding   %s' % a.emb)
    print('  base %s  adapter %s  pool %s  dim %d' % (meta.get('base'), meta.get('adapter'),
                                                      a.pool, g7_dim))
    assert not missing, ('%d of %d molecules have no embedding (first %s) -- re-run '
                         'embed_mols_g7.py on the full list'
                         % (len(missing), len(smiles), missing[0][:40]))

    mo, mo_dim = morgan_dict(smiles)
    banks = {'g7': (g7, g7_dim), 'morgan': (mo, mo_dim)}
    banks['g7+morgan'] = cat([g7, mo], [g7_dim, mo_dim])
    arms = [x for x in a.arms.split(',') if x]
    if 'g7+pretrained' in arms:
        t0 = time.time()
        pt, pt_dim = pretrained_dict(smiles, a.pretrained)
        print('  pretrained %s dim %d (%.0fs)' % (a.pretrained, pt_dim, time.time() - t0))
        banks['g7+pretrained'] = cat([g7, pt], [g7_dim, pt_dim])
        banks['pretrained'] = (pt, pt_dim)

    results = collections.defaultdict(list)
    info = None
    for seed in range(a.seeds):
        tr, va, te, info = (molecule_split(df, seed) if a.split == 'molecule'
                            else pair_random_split(df, seed))
        if seed == 0:
            print('split %s: %d molecules, %d of %d pairs usable, %d dropped across folds'
                  % (a.split, info['molecules'], info['pairs_kept'], info['pairs_total'],
                     info['pairs_dropped_cross_fold']))
            print('  train %d / val %d / test %d pairs' % (len(tr), len(va), len(te)))
        for arm in arms:
            # DualStream is a different ARCHITECTURE, not another embedding: it is the standing
            # best and uses Morgan + DRFP + the 28 edit features.
            fn = (rpe.train_and_predict_dualstream_film if arm == 'dualstream'
                  else rpe.train_and_predict_film_delta)
            bank, dim = banks['morgan' if arm == 'dualstream' else arm]
            t0 = time.time()
            # these return predictions only; the truth is the test frame's own delta column
            pred = fn(tr, va, te, bank, dim, seed)
            m = rpe.compute_metrics(te['delta'].values.astype(np.float32), np.asarray(pred))
            m['seconds'] = round(time.time() - t0, 1)
            m['dim'] = dim
            results[arm].append(m)
            print('  seed %d  %-14s MAE %.4f  Spearman %.3f  R2 %+.3f  (%ds, dim %d)'
                  % (seed, arm, m['mae'], m['spearman_r'], m['r2'], m['seconds'], dim))

    print('\n%-14s %8s %10s %8s' % ('arm', 'MAE', 'Spearman', 'R2'))
    summary = {}
    for arm in arms:
        rs = results[arm]
        f = lambda k: (float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs])))
        mae, sd = f('mae')
        summary[arm] = {'mae': mae, 'mae_sd': sd, 'spearman': f('spearman_r')[0],
                        'r2': f('r2')[0], 'dim': rs[0]['dim'], 'seeds': len(rs)}
        print('%-14s %.4f±%.3f  %7.3f  %+7.3f'
              % (arm, mae, sd, summary[arm]['spearman'], summary[arm]['r2']))

    # PAIRED analysis against the control. All arms see identical folds within a seed, so the
    # comparison that has power is the per-seed difference, not two independent means: the
    # between-seed spread here (Morgan 0.59-0.80 over three seeds) is several times any arm gap,
    # and averaging first throws away the pairing that cancels it.
    if 'morgan' in results:
        base = [r['mae'] for r in results['morgan']]
        print('\npaired vs morgan, per seed (positive = arm BEATS morgan)')
        for arm in arms:
            if arm == 'morgan':
                continue
            d = [b - r['mae'] for b, r in zip(base, results[arm])]
            wins = sum(1 for x in d if x > 0)
            print('  %-14s %s   mean %+.4f   wins %d/%d%s'
                  % (arm, ' '.join('%+.3f' % x for x in d), float(np.mean(d)), wins, len(d),
                     '' if wins in (0, len(d)) else '   <- SIGN FLIPS, no signal'))
            summary[arm]['paired_vs_morgan'] = [float(x) for x in d]
            summary[arm]['paired_mean'] = float(np.mean(d))
            summary[arm]['wins_vs_morgan'] = wins

    best = min(summary, key=lambda k: summary[k]['mae'])
    print('\nbest: %s (MAE %.4f)' % (best, summary[best]['mae']))
    if 'morgan' in summary and best != 'morgan':
        d = summary['morgan']['mae'] - summary[best]['mae']
        print('  beats Morgan-alone by %.4f MAE (%.1f%%); Morgan sd across seeds is %.3f, so treat '
              'a gap under that as noise' % (d, 100 * d / summary['morgan']['mae'],
                                             summary['morgan']['mae_sd']))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({'embedding': a.emb, 'embedding_meta': meta, 'pool': a.pool,
               'split': a.split, 'split_info': info, 'pretrained': a.pretrained,
               'summary': summary, 'per_seed': results}, open(a.out, 'w'), indent=1)
    print('wrote %s' % os.path.relpath(a.out, ROOT))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
