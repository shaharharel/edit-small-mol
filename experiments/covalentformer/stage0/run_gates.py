#!/usr/bin/env python
"""G1 (label reliability) and G3 (descriptor null) — the two gates before any GPU spend.

G1 — ARE THE LABELS STABLE? Perturb every atom by Gaussian noise at crystallographic scale and
re-derive the interaction fingerprint. If a 0.3 A jitter (roughly the coordinate error of a 2.0 A
structure) reshuffles the contact set, then CONTACT_ADD is measuring the deposition and not the
chemistry -- the same failure mode as the ETKDG planarity lottery, one level up.
Gate: mean Jaccard(IFP, IFP_perturbed) >= 0.6.

G3 — DOES 3D ADD ANYTHING OVER 2D? The binding question for CovRXN's pocket encoder. Predict each
CDL field from (a) ECFP4 of the hit alone and (b) ECFP4 PLUS pocket-geometry features, under
LEAVE-MPRO-OUT (Mpro is 39% of rows; a random split lets the model memorise one protein and both
arms look good). Gate: R2/accuracy(3D) - (2D) >= 0.15.
SIX prior constructions in this project found 3D geometry collapsing to topology. The prior on
passing is low, and that is exactly why this runs before the encoder is built rather than after.
"""
from __future__ import annotations
import os, sys, json, math, random, argparse, collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract_complexes as EX                                      # noqa: E402
from pocket_param_gate import parse_pdb                             # noqa: E402
from rdkit import Chem, RDLogger                                    # noqa: E402
from rdkit.Chem import AllChem                                      # noqa: E402
RDLogger.DisableLog('rdApp.*')
import numpy as np                                                  # noqa: E402

MPRO = 'P0DTD1'


def jitter(atoms, sd, rng):
    return [(a[0], a[1], a[2], a[3],
             a[4] + rng.gauss(0, sd), a[5] + rng.gauss(0, sd), a[6] + rng.gauss(0, sd),
             a[7]) for a in atoms]


def g1(pdb_dir, n, sd, seed):
    rng = random.Random(seed)
    import glob
    files = sorted(glob.glob(os.path.join(pdb_dir, '*.pdb')))
    rng.shuffle(files)
    js, done = [], 0
    for f in files:
        if done >= n:
            break
        prot, het = parse_pdb(f)
        link = EX.find_covalent_link(prot, het)
        if link is None:
            continue
        nuc, elec, lig, key, d = link
        base = set(EX.interaction_fingerprint(prot, lig, elec, nuc))
        if not base:
            continue
        p2, h2 = jitter(prot, sd, rng), jitter(het, sd, rng)
        l2 = EX.find_covalent_link(p2, h2)
        if l2 is None:
            js.append(0.0); done += 1; continue
        n2, e2, g2_, k2, d2 = l2
        pert = set(EX.interaction_fingerprint(p2, g2_, e2, n2))
        u = len(base | pert)
        js.append(len(base & pert) / u if u else 1.0)
        done += 1
    m = sum(js) / max(len(js), 1)
    return {'n': len(js), 'jitter_sd_A': sd, 'mean_jaccard': round(m, 4),
            'gate': 0.6, 'verdict': 'PASS' if m >= 0.6 else 'FAIL'}


def ridge_cv(X, y, folds, lams=(1e-2, 1e-1, 1, 10, 100)):
    """Grouped CV. lambda chosen on an INNER split of the SAME grouping -- a random inner split
    against a grouped outer split was worth 0.60 R2 of self-deception in this project before."""
    X = np.asarray(X, float); y = np.asarray(y, float)
    gs = sorted(set(folds)); folds = np.asarray(folds)
    preds = np.zeros_like(y)
    for g in gs:
        te = folds == g; tr = ~te
        if tr.sum() < 10 or te.sum() < 2:
            preds[te] = y[tr].mean() if tr.sum() else 0.0
            continue
        inner = [x for x in gs if x != g]
        half = set(inner[:max(1, len(inner)//2)])
        im = np.array([f in half for f in folds[tr]])
        best, bl = -9e9, lams[0]
        Xtr, ytr = X[tr], y[tr]
        for lam in lams:
            if im.sum() < 5 or (~im).sum() < 5:
                bl = lam; break
            A, b = Xtr[~im], ytr[~im]
            w = np.linalg.solve(A.T @ A + lam*np.eye(A.shape[1]), A.T @ b)
            p = Xtr[im] @ w
            ss = 1 - ((ytr[im]-p)**2).sum()/max(((ytr[im]-ytr[im].mean())**2).sum(), 1e-9)
            if ss > best:
                best, bl = ss, lam
        w = np.linalg.solve(Xtr.T @ Xtr + bl*np.eye(X.shape[1]), Xtr.T @ ytr)
        preds[te] = X[te] @ w
    ss_res = ((y-preds)**2).sum(); ss_tot = ((y-y.mean())**2).sum()
    return 1 - ss_res/max(ss_tot, 1e-9)


def ridge_cv_perfold(X, y, folds, lams=(1e-2, 1e-1, 1, 10, 100)):
    """Same CV as ridge_cv, but ALSO returns R2 for each held-out group separately.

    WHY: ridge_cv pools every out-of-fold prediction into ONE R2 against the GLOBAL mean. That
    satisfies "Mpro is its own fold" structurally -- Mpro is one group, so it is held out whole --
    but it does NOT satisfy "report per-fold, never pooled": a pooled number cannot say whether a
    delta is carried by the 61% non-Mpro rows or the 39% Mpro rows, and those are different
    claims. Mpro is ONE protein, so its fold is the only one that tests transfer to an unseen
    target at all.

    Two denominators are reported per group because they answer different questions and have been
    confused before:
      r2_own    -- against that group's OWN mean. "How much of the variance INSIDE this fold is
                   explained." This is the honest per-fold number.
      r2_global -- against the global mean, i.e. this group's contribution to the pooled figure.
                   Quoting it alone lets a fold look good purely by sitting near the global mean.
    """
    X = np.asarray(X, float); y = np.asarray(y, float)
    gs = sorted(set(folds)); folds = np.asarray(folds)
    preds = np.zeros_like(y)
    for g in gs:
        te = folds == g; tr = ~te
        if tr.sum() < 10 or te.sum() < 2:
            preds[te] = y[tr].mean() if tr.sum() else 0.0
            continue
        inner = [x for x in gs if x != g]
        half = set(inner[:max(1, len(inner)//2)])
        im = np.array([f in half for f in folds[tr]])
        best, bl = -9e9, lams[0]
        Xtr, ytr = X[tr], y[tr]
        for lam in lams:
            if im.sum() < 5 or (~im).sum() < 5:
                bl = lam; break
            A, b = Xtr[~im], ytr[~im]
            w = np.linalg.solve(A.T @ A + lam*np.eye(A.shape[1]), A.T @ b)
            p = Xtr[im] @ w
            ss = 1 - ((ytr[im]-p)**2).sum()/max(((ytr[im]-ytr[im].mean())**2).sum(), 1e-9)
            if ss > best:
                best, bl = ss, lam
        w = np.linalg.solve(Xtr.T @ Xtr + bl*np.eye(X.shape[1]), Xtr.T @ ytr)
        preds[te] = X[te] @ w
    gmean = y.mean()
    per = {}
    for g in gs:
        te = folds == g
        yt, pt = y[te], preds[te]
        per[str(g)] = {
            'n': int(te.sum()),
            'r2_own': float(1 - ((yt-pt)**2).sum()/max(((yt-yt.mean())**2).sum(), 1e-9)),
            'r2_global': float(1 - ((yt-pt)**2).sum()/max(((yt-gmean)**2).sum(), 1e-9)),
        }
    ss_res = ((y-preds)**2).sum(); ss_tot = ((y-gmean)**2).sum()
    return 1 - ss_res/max(ss_tot, 1e-9), per


def g3(cdl_path, complexes_path, nbits, seed):
    cx = {}
    for line in open(complexes_path):
        r = json.loads(line)
        if r.get('status') == 'ok':
            cx[r['pdb']] = r
    rows = [json.loads(l) for l in open(cdl_path)]
    rows = [r for r in rows if r.get('pdb_a') in cx]
    X2, X3, ys, grp = [], [], collections.defaultdict(list), []
    for r in rows:
        m = Chem.MolFromSmiles(r['hit'])
        if m is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nbits)
        v2 = np.zeros(nbits, np.int8); AllChem.DataStructs.ConvertToNumpyArray(fp, v2)
        c = cx[r['pdb_a']]
        pk = c.get('pocket', [])
        # pocket-geometry features IN THE REACTION FRAME: shell occupancies and per-axis spread
        xs = np.array([p['xyz'] for p in pk], float) if pk else np.zeros((1, 3))
        rad = np.linalg.norm(xs, axis=1)
        geo = [len(pk), float(rad.mean()), float(rad.std()),
               float((rad < 4).sum()), float((rad < 6).sum()), float((rad < 8).sum()),
               float(xs[:, 0].std()), float(xs[:, 1].std()), float(xs[:, 2].std()),
               float((xs[:, 2] > 0).mean()), float(c.get('n_ifp', 0)),
               float(c['bond'].get('angle_elec_nuc_cb') or 0.0)]
        X2.append(np.concatenate([v2, [1.0]]))
        X3.append(np.concatenate([v2, geo, [1.0]]))
        ys['heavy_delta'].append(float(r['cdl']['heavy_delta']))
        ys['contact_add_n'].append(float(len(r['cdl']['CONTACT_ADD'])))
        ys['warhead_swap'].append(1.0 if r['cdl']['WARHEAD'] != 'KEEP' else 0.0)
        grp.append(MPRO if r.get('protein') == MPRO else 'other_%d' % (len(grp) % 5))
    out = {'n': len(X2), 'nbits': nbits, 'gate_delta': 0.15, 'targets': {}}
    print('  G3 rows %d  (Mpro %d)' % (len(X2), sum(1 for g in grp if g == MPRO)))
    # PER-FOLD, NOT POOLED. ridge_cv_perfold was written for exactly this and was never wired in,
    # so every G3 number produced before this line was a POOLED figure -- one R2 over all
    # out-of-fold predictions against the GLOBAL mean. That satisfies "Mpro is held out whole"
    # structurally but NOT "report per-fold, never pooled": a pooled delta cannot say whether 3D
    # helps on the 61% non-Mpro rows or the 39% Mpro rows, and Mpro is the ONLY fold that tests
    # transfer to an unseen target at all. The pooled value is still emitted, for continuity with
    # the numbers already filed, but it is no longer the only thing reported.
    for tgt, y in ys.items():
        r2, per2 = ridge_cv_perfold(X2, y, grp)
        r3, per3 = ridge_cv_perfold(X3, y, grp)
        d = r3 - r2
        folds = {}
        for g in per2:
            d_own = per3[g]['r2_own'] - per2[g]['r2_own']
            # BOTH denominators are emitted, not just r2_own. The whole reason ridge_cv_perfold
            # computes two is that the GAP between them IS the pooling artifact: r2_global scores
            # a fold against the GLOBAL mean, so a fold whose own mean sits far from global can
            # look healthy there while being worse than its own mean. Writing only r2_own left
            # that claim unverifiable from the artifact -- the number that demonstrates the trap
            # was computed and thrown away.
            folds[g] = {'n': per2[g]['n'],
                        'R2_2D_own': round(per2[g]['r2_own'], 4),
                        'R2_3D_own': round(per3[g]['r2_own'], 4),
                        'delta_own': round(d_own, 4),
                        'R2_2D_global': round(per2[g]['r2_global'], 4),
                        'R2_3D_global': round(per3[g]['r2_global'], 4),
                        'verdict': 'PASS' if d_own >= 0.15 else 'FAIL'}
        out['targets'][tgt] = {'R2_2D_POOLED': round(r2, 4), 'R2_2D_plus_3D_POOLED': round(r3, 4),
                               'delta_POOLED': round(d, 4), 'per_fold': folds,
                               'verdict_POOLED': 'PASS' if d >= 0.15 else 'FAIL (3D adds nothing)'}
        print('  %-16s POOLED R2(2D) %+.4f  R2(2D+3D) %+.4f  delta %+.4f  %s'
              % (tgt, r2, r3, d, out['targets'][tgt]['verdict_POOLED']))
        for g in sorted(folds, key=lambda k: (k != MPRO, k)):
            f = folds[g]
            print('      %-12s n=%-5d R2_2D %+.4f  R2_3D %+.4f  delta %+.4f  %s'
                  % (g, f['n'], f['R2_2D_own'], f['R2_3D_own'], f['delta_own'], f['verdict']))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdb-dir', default='data/pdb')
    ap.add_argument('--cdl', default='data/cdl.jsonl')
    ap.add_argument('--complexes', default='data/complexes.jsonl')
    ap.add_argument('--g1-n', type=int, default=120)
    ap.add_argument('--g1-sd', type=float, default=0.3)
    ap.add_argument('--nbits', type=int, default=512)
    ap.add_argument('--seed', type=int, default=20260920)
    ap.add_argument('--out', default='results/gates/G1_G3.json')
    a = ap.parse_args()

    print('G1 label reliability: IFP under %.2f A coordinate jitter' % a.g1_sd); sys.stdout.flush()
    r1 = g1(a.pdb_dir, a.g1_n, a.g1_sd, a.seed)
    print('  n=%d  mean Jaccard %.4f  (gate %.2f)  -> %s'
          % (r1['n'], r1['mean_jaccard'], r1['gate'], r1['verdict'])); sys.stdout.flush()

    print('\nG3 descriptor null, LEAVE-MPRO-OUT + 5 grouped folds'); sys.stdout.flush()
    r3 = g3(a.cdl, a.complexes, a.nbits, a.seed)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({'G1': r1, 'G3': r3}, open(a.out, 'w'), indent=2)
    # A target PASSES only if it passes on EVERY fold, Mpro included. The pooled verdict is kept
    # for continuity but is NOT what decides the gate: a pooled delta can clear a bar that no
    # individual fold clears, and Mpro (39% of rows) is the only fold testing an unseen target.
    anyp = any(all(f['verdict'] == 'PASS' for f in v['per_fold'].values())
               for v in r3['targets'].values())
    print('\nG1 %s | G3 %s' % (r1['verdict'], 'PASS on >=1 target' if anyp else 'FAIL on ALL'))
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()
