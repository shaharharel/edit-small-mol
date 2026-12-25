#!/usr/bin/env python3
"""Does the generative model's representation improve ABSOLUTE pIC50 prediction over a fingerprint?

    python experiments/run_absolute_ic50_probe.py --target zap70 --emb <affinity_g7_emb.npz>
    python experiments/run_absolute_ic50_probe.py --target btk   --emb ... --pretrain

WHY THIS SCRIPT EXISTS, AND WHAT THE PREVIOUS ONE GOT WRONG. `run_ic50_head_iteration.py` asked the
question in the DELTA frame on a both-molecules-new split: predict delta(A->B) where neither A nor B
was ever seen. Every arm there lost to predicting zero (best 0.6554 against a 0.6473 floor on BTK),
and I read that as "no signal in the data". It is not. It is a property of that frame: with both
molecules unseen and no anchor, the only route to the delta is the edit itself, and 12.5k pairs on
one target is not enough to learn it. The same molecules in the ABSOLUTE frame support
MAE 0.469 +- 0.056, Spearman 0.799, R2 0.617 on ZAP70 (results/paper_evaluation/
zap70_film_anchor_absolute_10fold.json, 10 folds over 280 molecules), and the v2 Morgan ensemble
reached R2 0.449. So the instrument works; the earlier frame was the problem.

The question the project actually needs answered is therefore asked here: holding the protocol fixed
at the one with demonstrated signal, does a frozen 14B chemistry LLM's hidden state (g7 =
chemdfm_pocket_g3g4_int_ext, 5120-dim) buy anything over Morgan FP, beside it, or neither?

THREE DESIGN CHOICES THAT DECIDE WHETHER THE ANSWER MEANS ANYTHING.

1. A TRIVIAL FLOOR IS AN ARM, NOT A FOOTNOTE. Predicting the training mean is reported in the same
   table as every model. This is the check whose absence let the delta run produce five arms and a
   conclusion before anyone noticed they were all worse than a constant.

2. RIDGE BEFORE MLP. On 257 molecules an MLP's seed-to-seed spread (0.59-0.80 MAE on an unchanged
   arm, measured) exceeds any gap between representations, so the comparison would measure
   initialisation. Ridge on the same folds is deterministic and closed-form, so a representation
   difference is a representation difference. The MLP arms run too, but Ridge is the primary read.

3. THE SAME FOLDS FOR EVERY ARM, AND PAIRED PER-FOLD REPORTING. A mean of means hides sign flips.
   Each arm's per-fold difference against the Morgan baseline is printed, with the count of folds it
   wins; an arm that wins 6/10 by 0.01 has not beaten anything.

PRETRAINING USES THE OTHER TARGETS' LABELS. 6,342 molecule-target rows over 5 kinases, from which
every evaluation molecule was already excluded by SMILES as well as by target when the benchmark was
cut (prepare_affinity_benchmark.py asserts the disjointness). The MLP is pretrained to predict
absolute pIC50 pooled over those targets, then fine-tuned on the evaluation target -- this is the
"additional labelled data" route, and it is applied identically to every representation so it cannot
flatter one of them.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, 'data', 'affinity_bench')
N_FOLDS = 10
SEEDS = (0, 1, 2)


# ---------------------------------------------------------------- data

def mol_table(path):
    """One row per (target, molecule) with its median pIC50 across assays."""
    d = pd.read_csv(path)
    a = d[['mol_a', 'value_a', 'target_chembl_id']].rename(
        columns={'mol_a': 'smiles', 'value_a': 'y'})
    b = d[['mol_b', 'value_b', 'target_chembl_id']].rename(
        columns={'mol_b': 'smiles', 'value_b': 'y'})
    m = pd.concat([a, b], ignore_index=True).dropna(subset=['y'])
    g = m.groupby(['target_chembl_id', 'smiles'], as_index=False)['y'].median()
    return g


FP = {'bits': 2048, 'radius': 2, 'counts': False}  # set from argv; defaults preserve old results


def morgan(smiles, n_bits=None, radius=None, counts=None):
    """Morgan fingerprint. Binary 2048 r2 by default, which is what every earlier run used.

    WHY THIS IS NOW CONFIGURABLE. The 2048-bit BINARY fingerprint is under-specified, and on ZAP70
    that alone manufactured most of this script's headline effect. Measured on 257 molecules,
    10 folds x 10 seeds, identical folds, RidgeCV, morgan -> morgan+g7:

        morgan_r2_2048_binary   0.5063 -> 0.4916   gain +0.0148 +/- 0.0106   9/10 seeds
        morgan_r2_4096_counts   0.4977 -> 0.4923   gain +0.0054 +/- 0.0096   7/10 seeds
        morgan_r3_4096_counts   0.4907 -> 0.4858   gain +0.0049 +/- 0.0091   7/10 seeds

    So two thirds of the LLM's apparent contribution was a gap the fingerprint closes by itself
    once it is allowed substructure COUNTS and 4096 bits. The cross-target sign test in run_multi()
    was computed on the binary 2048 setting, so it has to be recomputed here before the
    complementarity claim can be stated at all. Defaults are left unchanged so previously written
    result files remain reproducible; pass --fp-counts --fp-bits 4096 for the stronger baseline.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    n_bits = FP['bits'] if n_bits is None else n_bits
    radius = FP['radius'] if radius is None else radius
    counts = FP['counts'] if counts is None else counts
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    out = np.zeros((len(smiles), n_bits), dtype=np.float32)
    bad = []
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            bad.append(i)
            continue
        v = gen.GetCountFingerprintAsNumPy(mol) if counts else gen.GetFingerprintAsNumPy(mol)
        out[i] = np.asarray(v, dtype=np.float32)
    return out, bad


def load_g7(path, pool='mean'):
    """SMILES -> frozen LLM vector, from either pooling stored by embed_mols_g7.py.

    `mean` averages the last hidden layer over molecule tokens only; `last` takes the final
    position, which for a decoder is the one trained to carry the summary. They can disagree, and
    which one carries affinity information is an empirical question nobody has asked yet here.
    """
    d = np.load(path, allow_pickle=True)
    assert pool in d, 'npz has no %r pooling (has %s)' % (pool, list(d.keys()))
    return {s: v for s, v in zip(d['smiles'], d[pool])}, int(d[pool].shape[1])


# ---------------------------------------------------------------- folds

def folds_by_molecule(n, seed, k=N_FOLDS):
    """k disjoint molecule folds. Molecules, not rows -- a molecule never spans folds."""
    idx = np.arange(n)
    np.random.RandomState(seed).shuffle(idx)
    return [idx[i::k] for i in range(k)]


# ---------------------------------------------------------------- metrics

def score(y, p):
    from scipy.stats import pearsonr, spearmanr
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {'mae': float(np.mean(np.abs(y - p))),
            'rmse': float(np.sqrt(np.mean((y - p) ** 2))),
            'r2': 1.0 - ss_res / ss_tot if ss_tot > 0 else float('nan'),
            'spearman': float(spearmanr(y, p).statistic),
            'pearson': float(pearsonr(y, p).statistic)}


# ---------------------------------------------------------------- arms

ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)


def fit_ridge(xtr, ytr, xte, alphas=ALPHAS):
    """Ridge with alpha chosen by efficient leave-one-out CV on the training folds only.

    RidgeCV's SVD path decomposes the training matrix ONCE and reads off the LOO error for every
    alpha from it. The hand-rolled alternative -- an inner 5-fold loop refitting per alpha -- costs
    25 fits per fold instead of one decomposition, which on a 2,000 x 7,168 matrix is the difference
    between a target finishing in a minute and in an hour. The selection criterion becomes squared
    error rather than MAE, which is a real but minor mismatch with the reported metric; it applies
    identically to every arm, so it cannot favour one representation.
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(xtr)
    xtr_s, xte_s = sc.transform(xtr), sc.transform(xte)
    m = RidgeCV(alphas=alphas).fit(xtr_s, ytr)
    return m.predict(xte_s), {'alpha': float(m.alpha_)}


def fit_mlp(xtr, ytr, xte, seed=0, hidden=256, epochs=600, lr=1e-3, wd=1e-4,
            dropout=0.2, init_state=None, patience=80, batch=32):
    """Small MLP, L1 loss, early stopping on a carved-out slice of the training folds.

    `init_state` lets a pretrained body be loaded before fine-tuning; the architecture is identical
    either way so the two arms differ only in initialisation.

    MINI-BATCHED, AND THAT CORRECTION MATTERS. The first version took ONE full-batch step per
    epoch, so with patience 40 it got a few hundred gradient steps -- and the resulting table said
    mlp/morgan 0.675 against ridge/morgan 0.499, i.e. it measured my optimiser budget rather than
    the representation. A sparse 2048-bit fingerprint needs far more steps than a dense 5120-d
    hidden state to reach the same place, so an under-trained MLP silently flatters the LLM arm --
    exactly the direction that would have made the headline claim look stronger than it is.
    """
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    torch.backends.mps.is_available = lambda: False  # CPU only: MPS crashes under this workload
    mu, sd = xtr.mean(0, keepdims=True), xtr.std(0, keepdims=True) + 1e-6
    ymu, ysd = float(ytr.mean()), float(ytr.std()) + 1e-6
    xt = torch.tensor((xtr - mu) / sd, dtype=torch.float32)
    yt = torch.tensor((ytr - ymu) / ysd, dtype=torch.float32)
    xv = torch.tensor((xte - mu) / sd, dtype=torch.float32)

    n_val = max(16, int(0.15 * len(xt)))
    perm = torch.randperm(len(xt), generator=torch.Generator().manual_seed(seed))
    vi, ti = perm[:n_val], perm[n_val:]

    net = build_mlp(xtr.shape[1], hidden, dropout)
    if init_state is not None:
        net.load_state_dict(init_state)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.L1Loss()
    best, best_state, bad = np.inf, None, 0
    g = torch.Generator().manual_seed(seed + 1)
    for _ in range(epochs):
        net.train()
        for b in ti[torch.randperm(len(ti), generator=g)].split(batch):
            opt.zero_grad()
            lossf(net(xt[b]).squeeze(-1), yt[b]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(lossf(net(xt[vi]).squeeze(-1), yt[vi]))
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        p = net(xv).squeeze(-1).numpy()
    return p * ysd + ymu, {'val_l1': best}


def build_mlp(in_dim, hidden, dropout):
    import torch.nn as nn
    return nn.Sequential(
        nn.LayerNorm(in_dim),
        nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden // 2, 1))


def pretrain_body(x, y, in_dim, hidden=256, dropout=0.2, epochs=400, seed=0, lr=1e-3):
    """Pooled multi-target absolute-pIC50 pretraining; returns a state dict for fine-tuning."""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    mu, sd = x.mean(0, keepdims=True), x.std(0, keepdims=True) + 1e-6
    ymu, ysd = float(y.mean()), float(y.std()) + 1e-6
    xt = torch.tensor((x - mu) / sd, dtype=torch.float32)
    yt = torch.tensor((y - ymu) / ysd, dtype=torch.float32)
    net = build_mlp(in_dim, hidden, dropout)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.L1Loss()
    bs = 512
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        net.train()
        for i in torch.randperm(len(xt), generator=g).split(bs):
            opt.zero_grad()
            lossf(net(xt[i]).squeeze(-1), yt[i]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    return {k: t.detach().clone() for k, t in net.state_dict().items()}


# ---------------------------------------------------------------- driver

def run_multi(a):
    """The same Ridge comparison, replicated independently on every embedded target.

    WHY THIS IS THE REAL TEST. The single-target result (BTK: -5.2% MAE, 10/10 folds, p=0.002) is
    one number from one protein, and a representation can look good on one kinase for reasons that
    have nothing to do with chemistry -- g7's SFT corpus is kinase-heavy, so familiarity and
    competence are confounded. Replicating per target turns the question into a sign test across
    proteins: on how many targets does adding the LLM state beat the fingerprint? That statistic
    cannot be bought with one lucky fold.

    NO PRETRAINING IS USED HERE, WHICH IS WHAT MAKES IT CLEAN. Five of these targets WERE the
    pretraining pool, so a pretrained MLP body has seen their labels. Ridge is refit from scratch
    inside every fold of every target, so nothing crosses over; the pretrained arms are deliberately
    unavailable in this mode.
    """
    g7, g7_dim = load_g7(a.emb, a.pool)
    tabs = [mol_table(os.path.join(BENCH, f))
            for f in ('zap70_pairs.csv', 'btk_pairs.csv', 'pretrain_pairs.csv')]
    tab = pd.concat(tabs, ignore_index=True)
    tab = tab[tab.smiles.isin(g7.keys())].reset_index(drop=True)

    counts = tab.target_chembl_id.value_counts()
    targets = [t for t, c in counts.items() if c >= a.min_mols]
    print('%d targets with >=%d embedded molecules (of %d present)'
          % (len(targets), a.min_mols, len(counts)))

    rows, per_target = [], []
    for t in targets:
        sub = tab[tab.target_chembl_id == t].reset_index(drop=True)
        y = sub.y.values.astype(np.float64)
        fp, bad = morgan(sub.smiles.tolist())
        if bad:
            keep = np.setdiff1d(np.arange(len(sub)), np.asarray(bad, dtype=int))
            sub, y, fp = sub.iloc[keep].reset_index(drop=True), y[keep], fp[keep]
        gm = np.stack([g7[s] for s in sub.smiles]).astype(np.float64)
        reps = {'morgan': fp, 'g7': gm, 'morgan+g7': np.hstack([fp, gm])}
        if a.controls:
            rs = np.random.RandomState(0)
            reps['morgan+g7shuf'] = np.hstack([fp, gm[rs.permutation(len(gm))]])

        tr_rows = []
        for seed in range(a.multi_seeds):
            for fi, te in enumerate(folds_by_molecule(len(y), seed, a.folds)):
                tr = np.setdiff1d(np.arange(len(y)), te)
                tr_rows.append(dict(seed=seed, fold=fi, arm='trivial (train mean)',
                                    **score(y[te], np.full(len(te), y[tr].mean()))))
                for name, x in reps.items():
                    p, _ = fit_ridge(x[tr], y[tr], x[te])
                    tr_rows.append(dict(seed=seed, fold=fi, arm='ridge / %s' % name,
                                        **score(y[te], p)))
        d = pd.DataFrame(tr_rows)
        d['target'] = t
        d['n_molecules'] = len(y)
        rows.append(d)

        s = d.groupby('arm')['mae'].mean()
        key = ['seed', 'fold']
        b = d[d.arm == 'ridge / morgan'].set_index(key)['mae']
        rec = {'target': t, 'n_molecules': int(len(y)),
               'mae_morgan': float(s['ridge / morgan']), 'mae_g7': float(s['ridge / g7']),
               'mae_both': float(s['ridge / morgan+g7']),
               'r2_morgan': float(d[d.arm == 'ridge / morgan'].r2.mean()),
               'r2_both': float(d[d.arm == 'ridge / morgan+g7'].r2.mean()),
               'mae_trivial': float(s['trivial (train mean)'])}
        for arm, lab in (('ridge / g7', 'g7'), ('ridge / morgan+g7', 'both'),
                         ('ridge / morgan+g7shuf', 'shuf')):
            if arm not in set(d.arm):
                continue
            diff = (b - d[d.arm == arm].set_index(key)['mae']).dropna()
            rec['d_' + lab] = float(diff.mean())
            rec['wins_' + lab] = int((diff > 0).sum())
            rec['nfold_' + lab] = int(len(diff))
        per_target.append(rec)
        print('  %-15s n=%5d  morgan %.4f  g7 %+.4f  both %+.4f  (R2 %.3f -> %.3f)'
              % (t, len(y), rec['mae_morgan'], rec['d_g7'], rec['d_both'],
                 rec['r2_morgan'], rec['r2_both']))

    pt = pd.DataFrame(per_target)
    print('\n%d targets, %d molecules total' % (len(pt), int(pt.n_molecules.sum())))
    print('%-15s %6s %8s %9s %9s %9s' % ('target', 'n', 'morgan', 'd(g7)', 'd(both)', 'd(shuf)'))
    for _, r in pt.sort_values('n_molecules', ascending=False).iterrows():
        print('%-15s %6d %8.4f %+9.4f %+9.4f %s'
              % (r.target, r.n_molecules, r.mae_morgan, r.d_g7, r.d_both,
                 ('%+9.4f' % r.d_shuf) if 'd_shuf' in r and pd.notna(r.get('d_shuf')) else
                 '        -'))

    from scipy.stats import binomtest, wilcoxon
    print('\ncross-target sign test (how many targets does the arm beat morgan on?)')
    for lab, name in (('d_g7', 'g7 alone'), ('d_both', 'morgan+g7'), ('d_shuf', 'morgan+g7shuf')):
        if lab not in pt.columns:
            continue
        v = pt[lab].dropna().values
        if not len(v):
            continue
        k = int((v > 0).sum())
        print('  %-16s %2d/%2d targets  mean dMAE %+.4f  binomial p=%.3g  wilcoxon p=%.3g'
              % (name, k, len(v), v.mean(), binomtest(k, len(v)).pvalue,
                 wilcoxon(v).pvalue if len(v) >= 6 else float('nan')))

    out = a.out or os.path.join(ROOT, 'results', 'paper_evaluation',
                                'absolute_ic50_probe_multitarget.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({'min_mols': a.min_mols, 'folds': a.folds, 'seeds': a.multi_seeds,
               'per_target': per_target,
               'per_fold': pd.concat(rows, ignore_index=True).to_dict('records')},
              open(out, 'w'), indent=1)
    print('wrote %s' % os.path.relpath(out, ROOT))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', default='zap70', choices=['zap70', 'btk'])
    ap.add_argument('--all-targets', action='store_true',
                    help='replicate the Ridge comparison on every embedded target (sign test)')
    ap.add_argument('--min-mols', type=int, default=150,
                    help='smallest target to include in --all-targets')
    ap.add_argument('--multi-seeds', type=int, default=1,
                    help='fold reshuffles per target; 1 keeps the folds genuinely disjoint')
    ap.add_argument('--emb', required=True, help='g7 embedding npz (smiles + mean/last)')
    ap.add_argument('--pool', default='mean', choices=['mean', 'last'],
                    help='which stored pooling of the LLM state to probe')
    ap.add_argument('--llm-name', default=None,
                    help='label for the LLM arms, e.g. g7 or chemdfm-base')
    ap.add_argument('--pretrain', action='store_true',
                    help='add arms fine-tuned from a multi-target pretrained body')
    ap.add_argument('--no-mlp', action='store_true', help='Ridge arms only (fast)')
    ap.add_argument('--controls', action='store_true',
                    help='add width-matched null arms (random features, shuffled g7)')
    ap.add_argument('--folds', type=int, default=N_FOLDS)
    ap.add_argument('--fp-bits', type=int, default=2048)
    ap.add_argument('--fp-radius', type=int, default=2)
    ap.add_argument('--fp-counts', action='store_true',
                    help='substructure COUNTS instead of a bit vector -- see morgan() docstring; '
                         'the binary default manufactured most of the LLM gain on ZAP70')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    FP.update(bits=a.fp_bits, radius=a.fp_radius, counts=a.fp_counts)
    print('fingerprint: morgan r%d %d %s'
          % (FP['radius'], FP['bits'], 'counts' if FP['counts'] else 'binary'))

    if a.all_targets:
        return run_multi(a)

    tab = mol_table(os.path.join(BENCH, '%s_pairs.csv' % a.target))
    g7, g7_dim = load_g7(a.emb, a.pool)
    have = tab.smiles.isin(g7.keys())
    if not have.all():
        print('dropping %d of %d molecules with no g7 embedding' % ((~have).sum(), len(tab)))
        tab = tab[have].reset_index(drop=True)

    smiles = tab.smiles.tolist()
    y = tab.y.values.astype(np.float64)
    fp, bad = morgan(smiles)
    assert not bad, 'unparseable SMILES at %s' % bad[:5]
    gm = np.stack([g7[s] for s in smiles]).astype(np.float64)
    print('%s: %d molecules | pIC50 %.2f-%.2f mean %.2f sd %.2f | morgan %d | g7 %d'
          % (a.target.upper(), len(y), y.min(), y.max(), y.mean(), y.std(), fp.shape[1], g7_dim))

    reps = {'morgan': fp, 'g7': gm, 'morgan+g7': np.hstack([fp, gm])}

    if a.controls:
        # Two null controls for the headline comparison. `morgan+g7` adds 5120 columns to `morgan`,
        # and under Ridge extra columns can help on their own -- more ways to spread the same
        # signal, a different effective penalty after alpha is retuned. These arms add 5120 columns
        # carrying NO molecule-specific information, so if either beats `morgan` the concatenation
        # win is an artifact of width rather than anything the LLM knows.
        rs = np.random.RandomState(0)
        reps['morgan+randn'] = np.hstack([fp, rs.randn(len(fp), gm.shape[1])])
        perm = rs.permutation(len(gm))  # g7 rows reassigned to the wrong molecules
        reps['morgan+g7shuf'] = np.hstack([fp, gm[perm]])

    pre_state = {}
    if a.pretrain:
        pt = mol_table(os.path.join(BENCH, 'pretrain_pairs.csv'))
        pt = pt[pt.smiles.isin(g7.keys())].reset_index(drop=True)
        leak = set(pt.smiles) & set(smiles)
        assert not leak, 'pretrain pool shares %d molecules with the eval target' % len(leak)
        pfp, pbad = morgan(pt.smiles.tolist())
        keep = np.setdiff1d(np.arange(len(pt)), np.asarray(pbad, dtype=int))
        pgm = np.stack([g7[s] for s in pt.smiles]).astype(np.float64)
        py = pt.y.values.astype(np.float64)[keep]
        preps = {'morgan': pfp[keep], 'g7': pgm[keep],
                 'morgan+g7': np.hstack([pfp, pgm])[keep]}
        print('pretraining on %d molecule-target rows over %d other targets (no overlap)'
              % (len(py), pt.target_chembl_id.nunique()))
        for name, x in preps.items():
            pre_state[name] = pretrain_body(x, py, x.shape[1])
            print('  pretrained body: %s' % name)

    rows = []
    for seed in SEEDS:
        fl = folds_by_molecule(len(y), seed, a.folds)
        for fi, te in enumerate(fl):
            tr = np.setdiff1d(np.arange(len(y)), te)
            ytr, yte = y[tr], y[te]
            rows.append(dict(seed=seed, fold=fi, arm='trivial (train mean)',
                             n_test=len(te), **score(yte, np.full(len(te), ytr.mean()))))
            for name, x in reps.items():
                p, _ = fit_ridge(x[tr], ytr, x[te])
                rows.append(dict(seed=seed, fold=fi, arm='ridge / %s' % name,
                                 n_test=len(te), **score(yte, p)))
                if a.no_mlp:
                    continue
                p, _ = fit_mlp(x[tr], ytr, x[te], seed=seed)
                rows.append(dict(seed=seed, fold=fi, arm='mlp / %s' % name,
                                 n_test=len(te), **score(yte, p)))
                if name in pre_state:
                    p, _ = fit_mlp(x[tr], ytr, x[te], seed=seed,
                                   init_state=pre_state[name])
                    rows.append(dict(seed=seed, fold=fi, arm='mlp+pt / %s' % name,
                                     n_test=len(te), **score(yte, p)))
        print('  seed %d done (%d folds)' % (seed, len(fl)))

    df = pd.DataFrame(rows)
    report(df, a.target)
    out = a.out or os.path.join(ROOT, 'results', 'paper_evaluation',
                                'absolute_ic50_probe_%s.json' % a.target)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({'target': a.target, 'n_molecules': int(len(y)), 'folds': a.folds,
               'seeds': list(SEEDS), 'per_fold': rows,
               'summary': summary(df).reset_index().to_dict('records')},
              open(out, 'w'), indent=1)
    print('wrote %s' % os.path.relpath(out, ROOT))
    return 0


def summary(df):
    g = df.groupby('arm')
    s = g[['mae', 'r2', 'spearman', 'pearson']].mean()
    s['mae_sd'] = g['mae'].std()
    return s.sort_values('mae')


def report(df, target):
    s = summary(df)
    print('\n%s absolute pIC50, %d folds x %d seeds' % (target.upper(), df.fold.nunique(),
                                                        df.seed.nunique()))
    print('%-24s %14s %8s %9s %8s' % ('arm', 'MAE', 'R2', 'Spearman', 'Pearson'))
    for arm, r in s.iterrows():
        print('%-24s %7.4f±%.3f %8.3f %9.3f %8.3f'
              % (arm, r['mae'], r['mae_sd'], r['r2'], r['spearman'], r['pearson']))

    floor = s.loc['trivial (train mean)', 'mae']
    print('\ntrivial floor MAE %.4f -- every arm above this line is not predicting anything' % floor)

    base = 'ridge / morgan'
    if base not in set(df.arm):
        return
    key = ['seed', 'fold']
    b = df[df.arm == base].set_index(key)['mae']
    print('\npaired per-fold vs %s (positive = arm is BETTER)' % base)
    for arm in s.index:
        if arm == base:
            continue
        o = df[df.arm == arm].set_index(key)['mae']
        d = (b - o).dropna()
        wins = int((d > 0).sum())
        verdict = ('CONSISTENT' if wins == len(d) else
                   'CONSISTENTLY WORSE' if wins == 0 else
                   'SIGN FLIPS -- no signal' if 0.3 < wins / len(d) < 0.7 else 'MOSTLY')
        print('  %-24s mean %+.4f  wins %2d/%d  %s'
              % (arm, d.mean(), wins, len(d), verdict))


if __name__ == '__main__':
    raise SystemExit(main())
