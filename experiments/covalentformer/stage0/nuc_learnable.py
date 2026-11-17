#!/usr/bin/env python
"""Is "which residue attacks this substrate" LEARNABLE from the substrate, per corpus?

WHY THIS RUNS NOW. With the rxn leak closed (#232), phase A's aux head lands at 36.6% against a
37.9% majority floor -- i.e. AT the floor. Two readings, and they have opposite consequences:

  H1  The model/head is too weak, or two epochs is too few.       -> keep the aux task, train more.
  H2  The LABEL CARRIES NO SUBSTRATE SIGNAL IN THIS CORPUS.       -> the aux task is VACUOUS in
      covrxn_pre by construction, and phase A's only value is generative pretraining.

A trained transformer landing at floor cannot distinguish these. A CEILING PROBE can: fit the
cheapest strong baseline (ECFP4 -> multinomial logistic regression) on the SAME split and see what
it gets. ECFP4 already reaches 81.4% on this task in the COMPLEX corpus, so it is a probe with
demonstrated power on the question; if it also lands at floor here, the label is the problem.

Run on BOTH corpora so the contrast is within one harness rather than across two write-ups.
"""
from __future__ import annotations
import os, sys, json, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

NUC = ['CYS', 'SER', 'THR', 'TYR', 'LYS', 'ASP', 'GLU', 'HIS', 'SEC']


def nuc_label(rxn):
    b = rxn[6:15]
    return int(np.argmax(b)) if max(b) > 0 else -100


def load(path, limit):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, DataStructs
    RDLogger.DisableLog('rdApp.*')
    X, y = [], []
    for i, l in enumerate(open(path)):
        if limit and i >= limit:
            break
        r = json.loads(l)
        c = nuc_label(np.asarray(r['rxn'], dtype=np.float32))
        if c < 0:
            continue
        m = Chem.MolFromSmiles(r['hit'])
        if m is None:
            continue
        a = np.zeros(2048, np.uint8)
        DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048), a)
        X.append(a); y.append(c)
    return np.asarray(X, np.float32), np.asarray(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', action='append', required=True,
                    help='a covrxn-format directory; repeatable')
    ap.add_argument('--limit-train', type=int, default=40000)
    ap.add_argument('--out', default='results/nuc_learnable.json')
    a = ap.parse_args()
    from sklearn.linear_model import LogisticRegression

    res = {}
    for d in a.data:
        Xtr, ytr = load(os.path.join(d, 'train.jsonl'), a.limit_train)
        Xva, yva = load(os.path.join(d, 'valid.jsonl'), 0)
        # Floor is the majority class OF TRAIN applied to valid -- the deployable constant
        # predictor -- not the majority of valid, which is an oracle a real model cannot use.
        maj = np.bincount(ytr, minlength=len(NUC)).argmax()
        floor = float((yva == maj).mean())
        clf = LogisticRegression(max_iter=300, C=1.0, n_jobs=-1)
        clf.fit(Xtr, ytr)
        acc = float(clf.score(Xva, yva))
        res[os.path.basename(d.rstrip('/'))] = {
            'n_train': int(len(ytr)), 'n_valid': int(len(yva)),
            'majority_class': NUC[maj], 'floor': round(floor, 4),
            'ecfp4_logreg': round(acc, 4), 'over_floor_pts': round(100 * (acc - floor), 2),
            'train_class_mix': {NUC[i]: int(c) for i, c in
                                enumerate(np.bincount(ytr, minlength=len(NUC))) if c},
        }
        print('%-16s n_tr %6d n_va %5d | floor %.1f%% (%s) | ECFP4 logreg %.1f%% | %+.2f pt'
              % (os.path.basename(d.rstrip('/')), len(ytr), len(yva), 100 * floor, NUC[maj],
                 100 * acc, 100 * (acc - floor)), flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=2)
    print()
    for k, v in res.items():
        verdict = ('LEARNABLE' if v['over_floor_pts'] > 5 else
                   'AT FLOOR -- the label carries no substrate signal in this corpus')
        print('%-16s %s' % (k, verdict))
    return 0


if __name__ == '__main__':
    sys.exit(main())
