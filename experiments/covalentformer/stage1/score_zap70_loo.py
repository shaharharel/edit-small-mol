#!/usr/bin/env python
"""Leave-one-out retrieval scoring for the ZAP70 cohort, with BOTH floors.

THE TEST. ZAP70 has no hit->analogue pairs, so "did the model find a real binder" is posed as
leave-one-out over the 280 measured actives: for seed i the TARGET SET is the other 279, and the
seed itself is EXCLUDED. That exclusion is the whole design. It makes the test unwinnable by
copying -- a model that echoes its input scores exactly zero, by construction, not by luck --
which is the objection #246 raised against the main retrieval table, where 11 training rows
literally taught copy=correct.

TWO FLOORS, because a bare hit rate means nothing without them:
  COPY   -- generate the seed itself. Scores 0 on exact match by construction; its NON-zero
            metrics (nn_target, warhead retention) are what a do-nothing model earns, and any
            model that fails to beat them has done nothing useful.
  RANDOM -- draw k molecules from the covalent training analogues, seeded and reproducible.
            This is the "how often does ANY covalent molecule happen to be a ZAP70 active"
            rate, and it is the number an enrichment claim must clear.

METRICS, all at k and all per seed:
  exact@k      any generation canonically equals a target  (PRIMARY)
  nn_target@k  best Tanimoto from any generation to the target set  (graded near-miss)
  in_band      best-NN lands in 0.40-0.70, the hit-to-lead similarity band
  warhead      generation retains a covalent warhead; same_wclass keeps the SEED's class
  copy_rate    generation equals the seed -- diagnostic, not a score

DENOMINATOR RULE (#239, #246): a seed whose generations are ALL unparseable still counts in the
denominator, scored 0. Dropping it would make the rate k-dependent, which is exactly the bug the
user caught when k=1 reported 2,669 rows and k=5 reported 371.
"""
from __future__ import annotations
import os, sys, json, argparse, random
import numpy as np

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, QED, Descriptors
RDLogger.DisableLog('rdApp.*')

WARHEADS = [
    ('acrylamide',      Chem.MolFromSmarts('C=CC(=O)[NX3]')),
    ('vinyl_sulfone',   Chem.MolFromSmarts('C=CS(=O)(=O)')),
    ('chloroacetamide', Chem.MolFromSmarts('[CH2](Cl)C(=O)[NX3]')),
    ('nitrile',         Chem.MolFromSmarts('[CX2]#[NX1]')),
    ('epoxide',         Chem.MolFromSmarts('C1OC1')),
    ('aldehyde',        Chem.MolFromSmarts('[CX3H1](=O)[#6]')),
    ('boronic',         Chem.MolFromSmarts('B(O)O')),
]
_GEN = AllChem.GetMorganGenerator(radius=2, fpSize=2048)


def canon(s):
    m = Chem.MolFromSmiles(s) if s else None
    return Chem.MolToSmiles(m) if m is not None else None


def fp(s):
    m = Chem.MolFromSmiles(s) if s else None
    return _GEN.GetFingerprint(m) if m is not None else None


def wclass(s):
    m = Chem.MolFromSmiles(s) if s else None
    if m is None:
        return None
    for nm, patt in WARHEADS:
        if patt is not None and m.HasSubstructMatch(patt):
            return nm
    return None


def score_seed(gens, seed_smi, tgt_canon, tgt_fps, seed_wc):
    """All metrics for ONE seed. gens may be empty or all-unparseable -> zeros, never dropped."""
    cg = [c for c in (canon(g) for g in gens) if c]
    out = {'n_parse': len(cg), 'exact': 0.0, 'nn_target': 0.0, 'in_band': 0.0,
           'has_warhead': 0.0, 'same_wclass': 0.0, 'copy_rate': 0.0, 'n_uniq': len(set(cg))}
    if not cg:
        return out
    out['exact'] = 1.0 if any(c in tgt_canon for c in cg) else 0.0
    out['copy_rate'] = sum(1 for c in cg if c == seed_smi) / len(cg)
    best = 0.0
    for c in cg:
        f = fp(c)
        if f is None:
            continue
        s = max(DataStructs.BulkTanimotoSimilarity(f, tgt_fps))
        best = max(best, s)
    out['nn_target'] = best
    out['in_band'] = 1.0 if 0.40 <= best <= 0.70 else 0.0
    wcs = [wclass(c) for c in cg]
    out['has_warhead'] = 1.0 if any(w for w in wcs) else 0.0
    out['same_wclass'] = 1.0 if (seed_wc and seed_wc in wcs) else 0.0
    return out


def agg(rows, key):
    """Mean over ALL seeds -- unanswered seeds are already zeros, never removed."""
    return float(np.mean([r[key] for r in rows])) if rows else 0.0


def report(name, rows, n_total):
    print('  %-10s n=%3d | exact@k %5.2f%% | nn_target %.3f | in_band %5.1f%% | '
          'warhead %5.1f%% | same_wclass %5.1f%% | copy %5.1f%%'
          % (name, n_total, 100 * agg(rows, 'exact'), agg(rows, 'nn_target'),
             100 * agg(rows, 'in_band'), 100 * agg(rows, 'has_warhead'),
             100 * agg(rows, 'same_wclass'), 100 * agg(rows, 'copy_rate')))
    return {'n': n_total, 'exact': agg(rows, 'exact'), 'nn_target': agg(rows, 'nn_target'),
            'in_band': agg(rows, 'in_band'), 'has_warhead': agg(rows, 'has_warhead'),
            'same_wclass': agg(rows, 'same_wclass'), 'copy_rate': agg(rows, 'copy_rate'),
            'mean_parsed': agg(rows, 'n_parse'), 'mean_uniq': agg(rows, 'n_uniq')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gen', required=True, help='gen_zap70_covrxn / gen_ladder output json')
    ap.add_argument('--actives', default='data/zap70/docking_results.csv')
    ap.add_argument('--random-pool', default='data/covrxn_clean2/train.jsonl',
                    help='source of the RANDOM floor draws (field: analogue)')
    ap.add_argument('--seed', type=int, default=20260922)
    ap.add_argument('--covalent-only', action='store_true',
                    help='restrict BOTH seeds and targets to actives carrying a warhead')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    rng = random.Random(a.seed)

    import csv
    acts = []
    for r in csv.DictReader(open(a.actives)):
        c = canon(r['smiles'])
        if c:
            acts.append(c)
    acts = list(dict.fromkeys(acts))
    # THE MISMATCH THIS FLAG EXISTS FOR. 248 of the 280 ChEMBL ZAP70 actives carry NO warhead --
    # they are reversible kinase inhibitors and peptidomimetics. Scored against the full set, a
    # covalent hit-to-lead model is being asked to retrieve chemistry it was never trained to
    # produce, and its ceiling is capped at 11.4% of the target set before it generates anything.
    # Both views are reported: FULL is "any known binder", COVALENT is the matched task.
    n_all = len(acts)
    n_cov = sum(1 for c in acts if wclass(c))
    print('actives %d (canonical, deduplicated) | carrying a warhead: %d (%.1f%%)'
          % (n_all, n_cov, 100.0 * n_cov / max(n_all, 1)))
    if a.covalent_only:
        acts = [c for c in acts if wclass(c)]
        print('--covalent-only: seeds AND targets restricted to %d covalent actives' % len(acts))
        if len(acts) < 10:
            print('  WARNING: n=%d is small; read exact@k as a count, not a rate.' % len(acts))
    afp = {c: fp(c) for c in acts}

    # FAIL LOUDLY, NOT AS A TRACEBACK. The random-floor pool lives with the CovRXN corpus, and on
    # a box that only has the LLM side it is simply absent -- which killed four scorings in a row
    # with a bare FileNotFoundError that my pipeline's success-only grep swallowed whole. A run
    # that produced no scores looked exactly like a run that printed nothing. Both floors must be
    # drawn from the SAME pool as every other arm or the numbers are not comparable, so this is a
    # hard stop with the fix in the message, never a silent skip.
    for path, what in ((a.gen, 'generation cohort'), (a.actives, 'ZAP70 actives'),
                       (a.random_pool, 'RANDOM-floor pool')):
        if not os.path.exists(path):
            sys.exit('FATAL: %s not found at %r.\n'
                     '  The RANDOM floor must come from the SAME covalent pool as every other\n'
                     '  arm, so it cannot be substituted or skipped. Copy it to this host:\n'
                     '    scp <host-with-corpus>:.../%s %s' % (what, path, path, path))

    d = json.load(open(a.gen))
    recs = d['records']
    k = d.get('summary', {}).get('k') or len(recs[0].get('gen_smiles_k') or [1])
    print('cohort %s | records %d | k %d' % (a.gen, len(recs), k))

    pool = [json.loads(l)['analogue'] for l in open(a.random_pool)]
    pool = [c for c in (canon(p) for p in pool) if c]
    print('random-floor pool %d covalent training analogues' % len(pool))

    model_rows, copy_rows, rand_rows = [], [], []
    skipped = 0
    for r in recs:
        seed_smi = canon(r.get('input') or r.get('hit'))
        if seed_smi is None:
            skipped += 1
            continue
        if a.covalent_only and seed_smi not in set(acts):
            continue          # non-covalent seed, excluded with its row from all three arms
        # LEAVE-ONE-OUT: the seed is removed from its own target set.
        tgt = [c for c in acts if c != seed_smi]
        tgt_fps = [afp[c] for c in tgt if afp[c] is not None]
        wc = wclass(seed_smi)
        gens = r.get('gen_smiles_k') or ([r['gen_smiles']] if r.get('gen_smiles') else [])
        model_rows.append(score_seed(gens, seed_smi, set(tgt), tgt_fps, wc))
        copy_rows.append(score_seed([seed_smi] * k, seed_smi, set(tgt), tgt_fps, wc))
        rand_rows.append(score_seed([rng.choice(pool) for _ in range(k)],
                                    seed_smi, set(tgt), tgt_fps, wc))
    if skipped:
        print('WARNING: %d records had an unparseable SEED and were excluded from all three '
              'arms equally (they are not model failures).' % skipped)
    n = len(model_rows)
    print('\nLEAVE-ONE-OUT RETRIEVAL, n=%d seeds, target = the OTHER %d actives' % (n, len(acts) - 1))
    out = {'gen': a.gen, 'k': k, 'n_seeds': n, 'n_actives': len(acts),
           'model': report('MODEL', model_rows, n),
           'copy': report('COPY', copy_rows, n),
           'random': report('RANDOM', rand_rows, n)}
    print('\n  exact@k over the RANDOM floor : %+.2f pt'
          % (100 * (out['model']['exact'] - out['random']['exact'])))
    print('  nn_target over the COPY floor : %+.3f'
          % (out['model']['nn_target'] - out['copy']['nn_target']))
    print('\n  READ THE COPY ROW FIRST: its exact@k is 0.00%% BY CONSTRUCTION (the seed is')
    print('  excluded from its own target set), so a non-zero value there is a harness bug.')
    if out['copy']['exact'] > 0:
        print('  *** FATAL-LEVEL: copy floor scored above zero. The leave-one-out exclusion is')
        print('      not working and no number in this table can be trusted.')
    if a.out:
        json.dump(out, open(a.out, 'w'), indent=1)
        print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
