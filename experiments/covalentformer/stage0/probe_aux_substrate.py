#!/usr/bin/env python
"""Is the aux head's WEAK ACCURACY a representation problem or an architecture limit?

THE OBSERVATION THAT MOTIVATES THIS. The aux head reaches 74.6-79.8% nucleophile accuracy WITH
the pocket. A plain logistic regression on ECFP4 with NO pocket reaches 81.2%, and with pocket
91.3%. A head cannot be beaten by a linear probe on strictly less information unless something
is wrong -- and the obvious suspect is what the head reads: MEAN-POOLED OUTPUT OF THE FROZEN
Mol2Mol ENCODER, which was trained for seq2seq translation, not molecule representation.

THIS PROBE DECIDES IT WITHOUT RETRAINING. Extract the exact tensor the aux head sees -- the
mean-pooled frozen encoder state -- and fit the SAME classifier on it that reaches 91.3% on
ECFP4. Protein-disjoint folds throughout. If pooled-encoder+pocket lands near 91%, the
representation is fine and the head/optimisation is the problem. If it lands near 75%, the
substrate is the problem and no amount of architecture work on the head will fix it.
"""
from __future__ import annotations
import os, sys, json, glob, argparse, collections
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_covrxn as T                                              # noqa: E402
from rdkit import Chem, RDLogger                                      # noqa: E402
from rdkit.Chem import AllChem, DataStructs                           # noqa: E402
RDLogger.DisableLog('rdApp.*')
# INLINED from run_gate3_v2 to break the import chain (run_gate3_v2 -> run_gates ->
# extract_complexes), none of which this probe needs. Verified identical: 8 octants x 3 shells
# x 4 residue classes = 96 occupancy cells, plus 8 per-octant free depths = 104 features.
HYDROPHOBIC = {'ALA','VAL','LEU','ILE','MET','PRO','GLY','CYS'}
AROMATIC = {'PHE','TYR','TRP','HIS'}
CHARGED = {'ASP','GLU','LYS','ARG'}
SHELLS = (4.0, 7.0, 10.0)


def _rc(r):
    return 1 if r in AROMATIC else (2 if r in CHARGED else (0 if r in HYDROPHOBIC else 3))


def pocket_features(pk):
    occ = np.zeros((8, len(SHELLS), 4), np.float32)
    near = np.full(8, 12.0, np.float32)
    for p in pk:
        x, y, z = p['xyz']
        r = (x * x + y * y + z * z) ** 0.5
        o = (1 if x >= 0 else 0) + 2 * (1 if y >= 0 else 0) + 4 * (1 if z >= 0 else 0)
        c = _rc(p.get('res', ''))
        for si, sh in enumerate(SHELLS):
            if r <= sh:
                occ[o, si, c] += 1.0
                break
        if r < near[o]:
            near[o] = r
    return np.concatenate([occ.ravel(), near])
from sklearn.linear_model import LogisticRegression                   # noqa: E402
from sklearn.model_selection import GroupKFold                        # noqa: E402

NUC = ['CYS', 'SER', 'THR', 'TYR', 'LYS', 'ASP', 'GLU', 'HIS', 'SEC']


def cv(X, y, g, k=5):
    X, y, g = np.asarray(X, float), np.asarray(y), np.asarray(g)
    acc = []
    for tr, te in GroupKFold(n_splits=k).split(X, y, g):
        if len(set(y[tr])) < 2:
            continue
        c = LogisticRegression(max_iter=3000, C=1.0).fit(X[tr], y[tr])
        acc.append((c.predict(X[te]) == y[te]).mean())
    return float(np.mean(acc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cdl', default='data/cdl.jsonl')
    ap.add_argument('--complexes', default='data/complexes.jsonl')
    ap.add_argument('--prior', default=None)
    ap.add_argument('--device', default='cuda')
    # THE DATA-SIZE CONTROL. The probe fits on 5,535 rows (5-fold -> ~4,428 per fit) while the
    # aux head trains on 2,360. That is 1.9x more data, so part of the 11-16 pt gap I attributed
    # to "the head" may simply be sample size. Sub-sampling the probe to the head's OWN budget
    # decides it: if the probe also falls to ~80%, the head is data-limited, not defective.
    ap.add_argument('--nrows', type=int, default=0)
    ap.add_argument('--out', default='results/gates/AUX_SUBSTRATE.json')
    a = ap.parse_args()

    prior = a.prior or sorted(glob.glob(os.path.join(
        os.environ.get('REINVENT', '.'), '**', 'mol2mol_*_similarity.prior'), recursive=True))[0]
    pk = torch.load(prior, map_location='cpu', weights_only=False)
    _v = pk['vocabulary']
    vocab = _v if isinstance(_v, T.Vocabulary) else T.Vocabulary(
        _v['tokens'] if isinstance(_v, dict) and 'tokens' in _v else _v)
    tok = T.SMILESTokenizer()
    model = T.CovRXN(use_rxn=False, use_pocket=False, **dict(pk['network_parameter']))
    model.load_state_dict(pk['network_state'], strict=False)
    model.to(a.device).eval()

    cx = {}
    for l in open(a.complexes):
        r = json.loads(l)
        if r.get('status') == 'ok':
            cx[r['pdb']] = r

    rows = []
    for l in open(a.cdl):
        r = json.loads(l)
        ca, cb = cx.get(r.get('pdb_a')), cx.get(r.get('pdb_b'))
        if not ca or not cb:
            continue
        nb = (cb.get('nuc') or {}).get('res')
        if nb not in NUC:
            continue
        m = Chem.MolFromSmiles(r['hit'])
        if m is None:
            continue
        rows.append((r['hit'], m, nb, pocket_features(ca.get('pocket', [])),
                     r.get('protein') or 'unk'))
    if a.nrows and a.nrows < len(rows):
        import random as _r
        _r.Random(20260921).shuffle(rows)
        rows = rows[:a.nrows]
        print('SUBSAMPLED to %d rows (the aux head\'s own training budget)' % a.nrows)
    print('rows %d | proteins %d' % (len(rows), len({x[4] for x in rows})))

    # POOLED FROZEN ENCODER -- exactly what aux_logits reads
    pooled = []
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            ch = rows[i:i + 64]
            enc = [np.asarray(vocab.encode(tok.tokenize(x[0]))).astype(np.int64)[:128] for x in ch]
            K = max(len(e) for e in enc)
            src = torch.zeros(len(ch), K, dtype=torch.long)
            sm = torch.zeros(len(ch), 1, K, dtype=torch.bool)
            for j, e in enumerate(enc):
                src[j, :len(e)] = torch.tensor(e); sm[j, 0, :len(e)] = True
            src, sm = src.to(a.device), sm.to(a.device)
            mem = model.encode(src, sm)
            msk = sm.squeeze(1).unsqueeze(-1).float()
            pooled.append(((mem * msk).sum(1) / msk.sum(1).clamp(min=1)).cpu().numpy())
    pooled = np.concatenate(pooled)

    fps = []
    for _, m, _, _, _ in rows:
        v = np.zeros(512, np.int8)
        DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(m, 2, 512), v)
        fps.append(v)
    fps = np.array(fps, float)
    pock = np.array([x[3] for x in rows], float)
    y = [x[2] for x in rows]
    g = [x[4] for x in rows]
    maj = collections.Counter(y).most_common(1)[0][1] / len(y)

    res = {'majority': maj}
    print('\nmajority floor %.1f%%  | PROTEIN-DISJOINT 5-fold\n' % (100 * maj))
    print('%-34s %10s' % ('substrate', 'nuc acc'))
    for name, X in (('ECFP4 only', fps),
                    ('POOLED FROZEN ENCODER only', pooled),
                    ('ECFP4 + pocket', np.hstack([fps, pock])),
                    ('POOLED ENCODER + pocket', np.hstack([pooled, pock]))):
        acc = cv(X, y, g)
        res[name] = acc
        print('%-34s %9.1f%%' % (name, 100 * acc))
    print('\nthe aux head reads POOLED ENCODER + pocket and reached 74.6-79.8%% in training.')
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=2)
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()
