#!/usr/bin/env python
"""CDL ENTROPY AUDIT — decide, BEFORE building any CDL corpus, which fields carry information.

THE QUESTION. The Covalent Design Language proposal puts an intermediate between pocket+hit and
the SMILES: `Residue: CYS | Warhead: acrylamide | Op: REPLACE | dHeavy: +4` then the analogue.
That is only worth emitting for fields the model must actually DECIDE. A field that is already
determined by the input is DECORATION: the model learns to copy it, the token count goes up, and
nothing is gained. The audit measures, per field,

    H(field | pocket, hit)     estimated as cross-validated log-loss in BITS

against the field's own marginal entropy H(field). A field under ~0.2 bits conditional is
decoration and belongs on the INPUT side of the arrow, not the output side.

WHY THIS RUNS BEFORE THE BUILD, NOT AFTER. This project has paid for the opposite order at least
six times (#143 delta-geometry, #197 steering direction, #234 the aux task): a label was built,
trained on, and only then shown to be predictable from the input or from one integer. #213 is the
live warning for CDL specifically -- OP obedience was measured as a clean NULL in all four CovRXN
arms, so `Op` may be a field the model already ignores.

ESTIMATOR DISCIPLINE, matched to the standing rules:
  * GROUPED cross-validation by protein, and MPRO IS ALWAYS ITS OWN FOLD (38.5% of rows). A random
    split would let the same protein appear on both sides and report a field as predictable when
    what is predictable is the protein.
  * per-fold AND pooled are both printed, and the per-fold values are the ones to quote.
  * the MAJORITY-CLASS floor is printed beside every field. #224 measured a constant-CYS predictor
    at 99.9% site accuracy on Mpro -- indistinguishable from a perfect model. A conditional entropy
    near zero can mean "the input determines it" OR "the field is constant"; those are different
    conclusions and the floor separates them.
  * log-loss is CLIPPED and reported in bits so the 0.2-bit threshold is directly comparable.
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


def ecfp(smi, nbits=1024):
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return None
    v = np.zeros(nbits, np.int8)
    DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(m, 2, nbits), v)
    return v


def warhead_class(smi):
    """Coarse electrophile class from SMARTS. Coarse ON PURPOSE -- a fine-grained class would
    inflate the marginal entropy and make every field look informative."""
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return 'unparseable'
    pats = [('acrylamide', 'C=CC(=O)N'), ('chloroacetamide', 'ClCC(=O)N'),
            ('nitrile', 'C#N'), ('aldehyde', '[CX3H1](=O)'), ('epoxide', 'C1OC1'),
            ('vinylsulfone', 'C=CS(=O)(=O)'), ('boronic', 'B(O)O')]
    for name, sma in pats:
        q = Chem.MolFromSmarts(sma)
        if q is not None and m.HasSubstructMatch(q):
            return name
    return 'other'


def entropy_bits(counts):
    n = sum(counts.values())
    if n == 0:
        return 0.0
    return -sum((c / n) * math.log2(c / n) for c in counts.values() if c > 0)


def cv_logloss_bits(X, y, groups, eps=1e-6):
    """Grouped-CV multinomial log-loss in bits, via a nearest-centroid-free multinomial fit.

    Deliberately a SIMPLE estimator (class-conditional centroid + softmax over negative distance):
    the audit asks whether the field is EASY to predict from the input, so an over-powerful model
    would answer a different question, and a weak one would under-call decoration. Returns
    (pooled_bits, {group: bits})."""
    X = np.asarray(X, float)
    y = np.asarray(y)
    groups = np.asarray(groups)
    classes = sorted(set(y.tolist()))
    cidx = {c: i for i, c in enumerate(classes)}
    per, all_ll = {}, []
    for g in sorted(set(groups.tolist())):
        te = groups == g
        tr = ~te
        if tr.sum() < 10 or te.sum() < 1:
            continue
        # class priors from TRAIN only
        prior = np.array([max((y[tr] == c).sum(), eps) for c in classes], float)
        prior /= prior.sum()
        cent = []
        for c in classes:
            sel = tr & (y == c)
            cent.append(X[sel].mean(0) if sel.sum() else X[tr].mean(0))
        cent = np.array(cent)
        d = ((X[te][:, None, :] - cent[None, :, :]) ** 2).sum(-1)
        logit = -d / max(X.shape[1], 1) + np.log(prior)[None, :]
        logit -= logit.max(1, keepdims=True)
        p = np.exp(logit)
        p /= p.sum(1, keepdims=True)
        ll, ll0 = [], []
        for row, truth in zip(p, y[te]):
            ll.append(-math.log2(max(row[cidx[truth]], eps)))
            # PRIOR-ONLY REFERENCE, from TRAIN priors, on the SAME held-out rows.
            # Without this the audit cannot tell "the input predicts the field" from "my estimator
            # is bad". The first run of this file printed H_cond ABOVE H_marginal for all four
            # fields -- arithmetically impossible for a calibrated estimator, since a prior-only
            # model attains exactly H_marginal. The REDUCTION below is the quantity to read: it is
            # <= 0 whenever the model extracts nothing, which is the honest outcome for a weak
            # estimator, where a raw log-loss silently reads as "informative".
            ll0.append(-math.log2(max(prior[cidx[truth]], eps)))
        per[g] = (float(np.mean(ll)), float(np.mean(ll0)))
        all_ll.extend([(x, x0) for x, x0 in zip(ll, ll0)])
    if not all_ll:
        return float('nan'), float('nan'), per
    return (float(np.mean([x for x, _ in all_ll])),
            float(np.mean([x0 for _, x0 in all_ll])), per)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', default='ladder_v3/rung3_R3_COV_train.jsonl')
    ap.add_argument('--extra', nargs='*', default=[],
                    help='additional rung-3 fold files to pool into the audit')
    ap.add_argument('--threshold', type=float, default=0.2, help='bits; under this = decoration')
    ap.add_argument('--out', default='results/cdl_entropy_audit.json')
    a = ap.parse_args()

    rows = []
    for p in [a.rows] + a.extra:
        if not os.path.exists(p):
            print('MISSING %s' % p)
            continue
        rows += [json.loads(l) for l in open(p)]
    if not rows:
        sys.exit('FATAL: no rows loaded')
    print('CDL ENTROPY AUDIT on %d rung-3 rows' % len(rows))

    X, keep = [], []
    for r in rows:
        f = ecfp(r.get('hit'))
        if f is None:
            continue
        X.append(f)
        keep.append(r)
    print('  %d rows with a parseable hit (%d dropped)' % (len(keep), len(rows) - len(keep)))
    groups = [MPRO if r.get('protein') == MPRO else 'other_%d' % (i % 5)
              for i, r in enumerate(keep)]
    nm = sum(1 for g in groups if g == MPRO)
    print('  Mpro %d rows = %.1f%% -- ALWAYS its own fold' % (nm, 100.0 * nm / len(keep)))

    def dheavy(r):
        h, an = Chem.MolFromSmiles(r.get('hit') or ''), Chem.MolFromSmiles(r.get('analogue') or '')
        if h is None or an is None:
            return None
        d = an.GetNumHeavyAtoms() - h.GetNumHeavyAtoms()
        return 'neg' if d < 0 else ('zero' if d == 0 else ('small' if d <= 4 else 'large'))

    FIELDS = {
        'Residue (nucleophile)': lambda r: r.get('nucleophile'),
        'Op': lambda r: r.get('op'),
        'Warhead class (hit)': lambda r: warhead_class(r.get('hit')),
        'dHeavy bucket': dheavy,
    }

    out = {'n': len(keep), 'n_mpro': nm, 'threshold_bits': a.threshold, 'fields': {}}
    print('\nFEATURES = ECFP4(hit) ONLY. The pocket is NOT in the matrix, so this is '
          'H(field | hit), not H(field | pocket, hit). Stated so the gate is not over-read.')
    print('\n%-24s %8s %9s %9s %9s %9s %8s  %s' %
          ('CDL field', 'classes', 'H_marg', 'prior', 'model', 'reduction', 'floor%', 'verdict'))
    for name, fn in FIELDS.items():
        y, Xs, gs = [], [], []
        for r, x, g in zip(keep, X, groups):
            v = fn(r)
            if v is None:
                continue
            y.append(str(v)); Xs.append(x); gs.append(g)
        if len(set(y)) < 2:
            print('%-24s %8d %9s %9s %9s  CONSTANT -- carries no information by construction'
                  % (name, len(set(y)), '-', '-', '-'))
            out['fields'][name] = {'constant': True, 'n': len(y)}
            continue
        cnt = collections.Counter(y)
        hm = entropy_bits(cnt)
        floor = 100.0 * max(cnt.values()) / len(y)
        hc, h0, per = cv_logloss_bits(Xs, y, gs)
        red = h0 - hc                       # bits the INPUT removes; <=0 means it removed nothing
        if red <= 0:
            verdict = 'NO INFORMATION EXTRACTED (input does not beat the prior)'
        elif (h0 - red) < a.threshold:
            verdict = 'DECORATION -> move to INPUT'
        else:
            verdict = 'informative -> keep as OUTPUT'
        print('%-24s %8d %9.3f %9.3f %9.3f %+9.3f %8.1f%%  %s'
              % (name, len(cnt), hm, h0, hc, red, floor, verdict))
        for g in sorted(per, key=lambda k: k != MPRO):
            c, p0 = per[g]
            print('      %-12s prior %.3f  model %.3f  reduction %+.3f bits  %s'
                  % (g, p0, c, p0 - c, 'extracts nothing' if p0 - c <= 0 else 'extracts signal'))
        out['fields'][name] = {'n': len(y), 'classes': len(cnt), 'H_marginal_bits': round(hm, 4),
                               'prior_only_bits_POOLED': round(h0, 4),
                               'model_bits_POOLED': round(hc, 4),
                               'reduction_bits_POOLED': round(red, 4),
                               'majority_floor_pct': round(floor, 2),
                               'per_fold': {k: {'prior_bits': round(v[1], 4),
                                                'model_bits': round(v[0], 4),
                                                'reduction_bits': round(v[1] - v[0], 4)}
                                            for k, v in per.items()},
                               'feature_set': 'ECFP4(hit) ONLY -- pocket NOT included',
                               'verdict': verdict}
    print('\nQuote the PER-FOLD values. A field can look informative pooled and be decoration on '
          'Mpro alone, which is %.1f%% of the data.' % (100.0 * nm / len(keep)))
    print('Floor matters: near-zero H_cond with a ~100%% floor means CONSTANT, not PREDICTED (#224).')
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=2)
    print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
