#!/usr/bin/env python
"""CDL GATE v2 — H(field | pocket, hit), properly conditioned and properly calibrated.

WHAT v1 GOT WRONG, AND WHY THIS FILE EXISTS. cdl_entropy_audit.py conditioned on ECFP4(hit) ONLY
-- the pocket was never in the feature matrix -- so it measured H(field | hit) while the gate asks
for H(field | pocket, hit). It also used a nearest-centroid stand-in whose log-loss came out ABOVE
the field's marginal entropy, which is arithmetically impossible for a calibrated estimator (a
prior-only model attains exactly H_marginal). Its per-field reductions were +0.001..+0.013 bits,
i.e. indistinguishable from the estimator simply failing. Nothing from v1 is quotable.

v2 fixes both:
  * FEATURES are ECFP4(hit) + the real 56-d POCKET vector from data/covrxn_clean2, which carries
    `op` and `warhead` as first-class fields -- the CDL fields themselves, not re-derived.
  * CLASSIFIER is multinomial logistic regression with L2, fit by gradient descent, so the output
    is a calibrated probability and its log-loss is a genuine conditional-entropy estimate.
  * LAMBDA is chosen on an INNER split that is GROUPED THE SAME WAY as the outer split. #182 paid
    0.60 R2 for exactly this mistake: a random inner split against a protein-disjoint outer split
    leaks, and the selected lambda is then tuned to a leak rather than to the task.

READING THE OUTPUT. The quantity to read is REDUCTION = prior_bits - model_bits, per fold:
  reduction <= 0        the input tells you nothing about the field -- the model must DECIDE it,
                        so the field belongs on the OUTPUT side of the CDL arrow
  0 < model < 0.2 bits  the field is nearly determined by the input -- DECORATION, move it to the
                        INPUT side; emitting it costs tokens and teaches copying
Both readings require the MAJORITY FLOOR beside them: #224 measured a constant-CYS predictor at
99.9% site accuracy on Mpro, indistinguishable from a perfect model. Near-zero conditional entropy
with a ~100% floor means the field is CONSTANT, not PREDICTED.

MPRO IS ALWAYS ITS OWN FOLD. It is a separate file here (train carries 0 Mpro rows, 100 proteins),
so the fold structure is honest by construction rather than by a filter.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs

RDLogger.DisableLog('rdApp.*')
MPRO = 'P0DTD1'


def ecfp(smi, nbits=512):
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return None
    v = np.zeros(nbits, np.float64)
    DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(m, 2, nbits), v)
    return v


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_logreg(X, Y1h, lam, iters=300, lr=0.5):
    """Multinomial logistic regression, L2-penalised, plain GD. Returns W (d+1, k).

    GD rather than a solver so this has no dependency beyond numpy; 300 iterations at lr 0.5 on
    standardised features is comfortably converged for this problem size, and the prior-only
    baseline below is the guard against under-fitting being mistaken for 'no information'."""
    n, d = X.shape
    k = Y1h.shape[1]
    Xb = np.hstack([X, np.ones((n, 1))])
    W = np.zeros((d + 1, k))
    for _ in range(iters):
        P = softmax(Xb @ W)
        G = Xb.T @ (P - Y1h) / n
        G[:-1] += lam * W[:-1]              # never penalise the intercept
        W -= lr * G
    return W


def bits(p, eps=1e-12):
    return -np.log2(np.clip(p, eps, 1.0))


def run_field(X, y, groups, lams, name, threshold, out):
    classes = sorted(set(y.tolist()))
    cidx = {c: i for i, c in enumerate(classes)}
    k = len(classes)
    cnt = collections.Counter(y.tolist())
    floor = 100.0 * max(cnt.values()) / len(y)
    hm = -sum((c / len(y)) * math.log2(c / len(y)) for c in cnt.values())

    per = {}
    for g in sorted(set(groups.tolist()), key=lambda s: s != MPRO):
        te = groups == g
        tr = ~te
        if tr.sum() < 50 or te.sum() < 5:
            continue
        Xtr, ytr = X[tr], y[tr]
        gtr = groups[tr]
        # INNER split, grouped the SAME way as the outer split (#182)
        inner_groups = sorted(set(gtr.tolist()))
        hold = set(inner_groups[::4])                 # every 4th protein held out inside train
        itr = np.array([gg not in hold for gg in gtr])
        best, best_ll = lams[0], float('inf')
        if itr.sum() > 50 and (~itr).sum() > 5:
            Y1 = np.zeros((int(itr.sum()), k))
            for i, c in enumerate(ytr[itr]):
                Y1[i, cidx[c]] = 1.0
            for lam in lams:
                W = fit_logreg(Xtr[itr], Y1, lam)
                P = softmax(np.hstack([Xtr[~itr], np.ones((int((~itr).sum()), 1))]) @ W)
                ll = np.mean([bits(P[i, cidx[c]]) for i, c in enumerate(ytr[~itr])])
                if ll < best_ll:
                    best_ll, best = ll, lam
        Y1 = np.zeros((len(ytr), k))
        for i, c in enumerate(ytr):
            Y1[i, cidx[c]] = 1.0
        W = fit_logreg(Xtr, Y1, best)
        P = softmax(np.hstack([X[te], np.ones((int(te.sum()), 1))]) @ W)
        model_bits = float(np.mean([bits(P[i, cidx[c]]) for i, c in enumerate(y[te])]))
        prior = np.array([max((ytr == c).sum(), 1) for c in classes], float)
        prior /= prior.sum()
        prior_bits = float(np.mean([bits(prior[cidx[c]]) for c in y[te]]))
        per[g] = {'n': int(te.sum()), 'lam': best, 'prior_bits': prior_bits,
                  'model_bits': model_bits, 'reduction_bits': prior_bits - model_bits}

    if not per:
        print('%-22s  NO USABLE FOLD' % name)
        return
    mb = float(np.mean([v['model_bits'] for v in per.values()]))
    pb = float(np.mean([v['prior_bits'] for v in per.values()]))
    red = pb - mb
    npos = sum(1 for v in per.values() if v['reduction_bits'] > 0)
    if red <= 0:
        verdict = 'NO INFORMATION EXTRACTED -> field is a real DECISION, keep as OUTPUT'
    elif mb < threshold:
        verdict = 'DECORATION -> move to INPUT side'
    else:
        verdict = 'partially predictable, still a decision -> keep as OUTPUT'
    print('%-22s %7d %8.3f %9.3f %9.3f %+10.3f %8.1f%%  %d/%d folds+  %s'
          % (name, k, hm, pb, mb, red, floor, npos, len(per), verdict))
    for g, v in sorted(per.items(), key=lambda kv: kv[0] != MPRO):
        print('      %-10s n=%-5d lam=%-6g prior %.3f  model %.3f  reduction %+.3f'
              % (g, v['n'], v['lam'], v['prior_bits'], v['model_bits'], v['reduction_bits']))
    out[name] = {'classes': k, 'H_marginal_bits': round(hm, 4), 'majority_floor_pct': round(floor, 2),
                 'prior_bits_MEAN_OF_FOLDS': round(pb, 4), 'model_bits_MEAN_OF_FOLDS': round(mb, 4),
                 'reduction_bits': round(red, 4), 'folds_positive': '%d/%d' % (npos, len(per)),
                 'per_fold': {g: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                                  for kk, vv in v.items()} for g, v in per.items()},
                 'verdict': verdict}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='data/covrxn_clean2')
    ap.add_argument('--threshold', type=float, default=0.2)
    ap.add_argument('--nbits', type=int, default=512)
    ap.add_argument('--out', default='results/cdl_gate_v2.json')
    a = ap.parse_args()

    rows = []
    for f in ('train.jsonl', 'valid.jsonl', 'test.jsonl', 'mpro.jsonl'):
        p = os.path.join(a.dir, f)
        if os.path.exists(p):
            rows += [json.loads(l) for l in open(p)]
    if not rows:
        sys.exit('FATAL: no covrxn rows under %s' % a.dir)

    Xf, Xp, keep = [], [], []
    for r in rows:
        f = ecfp(r.get('hit'), a.nbits)
        pk = r.get('pocket')
        if f is None or not isinstance(pk, list):
            continue
        Xf.append(f); Xp.append(np.asarray(pk, float)); keep.append(r)
    Xf = np.array(Xf); Xp = np.array(Xp)
    # standardise the pocket block; ECFP is already 0/1 and must NOT be rescaled per-bit
    Xp = (Xp - Xp.mean(0)) / (Xp.std(0) + 1e-9)
    X = np.hstack([Xf, Xp])
    groups = np.array([r.get('protein') if r.get('protein') == MPRO else
                       'prot_%s' % r.get('protein') for r in keep])
    nm = int((groups == MPRO).sum())
    print('CDL GATE v2 on %d rows | features = ECFP4(%d) + POCKET(%d) = %d dims'
          % (len(keep), a.nbits, Xp.shape[1], X.shape[1]))
    print('  Mpro %d rows = %.1f%% -- its own fold. %d distinct proteins.'
          % (nm, 100.0 * nm / len(keep), len(set(groups.tolist()))))
    # collapse the long tail of single-row proteins into pseudo-folds so folds are powered
    cc = collections.Counter(groups.tolist())
    grp2 = np.array([g if (g == MPRO or cc[g] >= 60) else 'other_%d' % (i % 4)
                     for i, g in enumerate(groups)])
    print('  fold structure: %s' % dict(collections.Counter(grp2.tolist()).most_common(8)))

    out = {}
    print('\n%-22s %7s %8s %9s %9s %10s %8s  %s'
          % ('CDL field', 'classes', 'H_marg', 'prior', 'model', 'reduction', 'floor%', 'verdict'))
    lams = [1e-4, 1e-3, 1e-2, 1e-1]
    for name, fn in (('Op', lambda r: r.get('op')),
                     ('Warhead action', lambda r: r.get('warhead'))):
        y, idx = [], []
        for i, r in enumerate(keep):
            v = fn(r)
            if v is not None:
                y.append(str(v)); idx.append(i)
        if len(set(y)) < 2:
            print('%-22s CONSTANT' % name); continue
        run_field(X[idx], np.array(y), grp2[idx], lams, name, a.threshold, out)

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump({'n': len(keep), 'n_mpro': nm, 'threshold_bits': a.threshold,
               'features': 'ECFP4(%d) + pocket56 standardised' % a.nbits, 'fields': out},
              open(a.out, 'w'), indent=2)
    print('\nQuote PER-FOLD. Mpro is %.1f%% of rows and is always separate.' % (100.0 * nm / len(keep)))
    print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
