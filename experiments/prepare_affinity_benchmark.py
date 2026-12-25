#!/usr/bin/env python3
"""Cut the ZAP70 / BTK affinity benchmark the IC50-head work is measured on, plus a pretrain pool.

    python experiments/prepare_affinity_benchmark.py --out-dir data/affinity_bench

Writes, for each named target, a within-assay MMP pair file with the columns the predictors in
run_paper_evaluation.py expect, plus one SMILES list per target for the LLM embedder, plus a
pretrain pool drawn from OTHER targets.

WHY NOT JUST USE THE EXISTING ZAP70 FILE. `data/exp5_zap70_within_assay_pairs.csv` is 3,001 pairs
over 257 molecules, and an honest both-molecules-new split leaves 241 test pairs -- too few to
separate two architectures, as the first probe showed (seed-to-seed spread 0.59-0.80 MAE on an
unchanged arm, several times any gap between arms). BTK is the fix: 25,184 pairs over 1,269
molecules in the canonical shared-pairs set, and 21.7% of its molecules carry a free acrylamide
against ZAP70's 8.2%, so it is both bigger and closer to the covalent chemistry this project
generates.

WITHIN-ASSAY ONLY, ALWAYS. Cross-assay deltas carry 1.39x the variance of within-assay ones (28% of
it lab noise, MEMORY.md's decomposition), so mixing them in makes the target noisier for every arm
and rewards whichever arm best fits noise. The flag is kept as a column so a reader can see it was
not silently dropped.

THE PRETRAIN POOL EXCLUDES THE EVALUATION TARGETS BY CHEMBL ID *AND* BY MOLECULE. Holding out the
target is not enough: the same compound is often measured against several kinases, so a molecule
that appears in ZAP70's test fold can arrive through another target's pairs and be seen in
pretraining. Both exclusions are applied and both counts are printed.
"""
import argparse
import collections
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHARED = os.path.join(ROOT, 'data', 'overlapping_assays', 'extracted',
                      'shared_pairs_deduped.csv')
ZAP70_FILE = os.path.join(ROOT, 'data', 'exp5_zap70_within_assay_pairs.csv')

TARGETS = {'BTK': 'CHEMBL5251', 'ZAP70': 'CHEMBL2803'}
COLUMNS = ['mol_a', 'mol_b', 'mol_a_id', 'mol_b_id', 'delta', 'value_a', 'value_b',
           'is_within_assay', 'target_chembl_id', 'assay_id']


def write(rows, path):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, '') for c in COLUMNS})
    return len(rows)


def mols_of(rows):
    s = set()
    for r in rows:
        s.add(r['mol_a'])
        s.add(r['mol_b'])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shared', default=SHARED)
    ap.add_argument('--zap70-file', default=ZAP70_FILE)
    ap.add_argument('--out-dir', default=os.path.join(ROOT, 'data', 'affinity_bench'))
    ap.add_argument('--pretrain-targets', type=int, default=40,
                    help='how many other targets to draw the pretrain pool from, largest first')
    ap.add_argument('--pretrain-max-mols', type=int, default=6000,
                    help='cap on distinct molecules in the pool -- it bounds the LLM embedding '
                         'cost, which is the real constraint (about 1.2 s a molecule on one A100)')
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    csv.field_size_limit(10 ** 7)

    want = set(TARGETS.values())
    by_target = collections.defaultdict(list)
    per_target_n = collections.Counter()
    with open(a.shared) as f:
        for r in csv.DictReader(f):
            if str(r.get('is_within_assay')).lower() not in ('true', '1'):
                continue
            t = r['target_chembl_id']
            per_target_n[t] += 1
            if t in want:
                by_target[t].append(r)

    out = {}
    # ZAP70 is not in the shared-pairs set at all; its pairs live in their own extraction, so it is
    # read from there and relabelled rather than reported as empty.
    if not by_target.get(TARGETS['ZAP70']):
        with open(a.zap70_file) as f:
            z = list(csv.DictReader(f))
        for r in z:
            r['is_within_assay'] = 'True'
            r['target_chembl_id'] = TARGETS['ZAP70']
        by_target[TARGETS['ZAP70']] = z
        print('ZAP70: absent from shared pairs; read %d pairs from %s'
              % (len(z), os.path.relpath(a.zap70_file, ROOT)))

    eval_mols = set()
    for name, cid in sorted(TARGETS.items()):
        rows = by_target.get(cid) or []
        ms = mols_of(rows)
        eval_mols |= ms
        p = os.path.join(a.out_dir, '%s_pairs.csv' % name.lower())
        write(rows, p)
        open(os.path.join(a.out_dir, '%s_smiles.txt' % name.lower()), 'w').write(
            '\n'.join(sorted(ms)) + '\n')
        out[name] = {'target': cid, 'pairs': len(rows), 'molecules': len(ms)}
        print('%-6s %-14s %6d within-assay pairs, %5d molecules -> %s'
              % (name, cid, len(rows), len(ms), os.path.basename(p)))

    # pretrain pool: the biggest OTHER targets, excluding every evaluation molecule
    # ONE pass over the 486 MB file, not one per target: the candidate targets are chosen from the
    # counts already in hand, then every row for any of them is collected together.
    others = [t for t, _ in per_target_n.most_common() if t not in want]
    candidates = set(others[:a.pretrain_targets])
    rows_by = collections.defaultdict(list)
    skipped_mol = 0
    with open(a.shared) as f:
        for r in csv.DictReader(f):
            if r['target_chembl_id'] not in candidates:
                continue
            if str(r.get('is_within_assay')).lower() not in ('true', '1'):
                continue
            if r['mol_a'] in eval_mols or r['mol_b'] in eval_mols:
                skipped_mol += 1
                continue
            rows_by[r['target_chembl_id']].append(r)

    # add targets largest-first until the molecule cap binds, so the pool is as broad as the
    # embedding budget allows rather than one giant target
    chosen, pool, pool_mols = [], [], set()
    for t in others:
        if t not in rows_by:
            continue
        ms = mols_of(rows_by[t])
        if pool_mols and len(pool_mols | ms) > a.pretrain_max_mols:
            continue
        chosen.append(t)
        pool += rows_by[t]
        pool_mols |= ms
        if len(pool_mols) >= a.pretrain_max_mols:
            break

    p = os.path.join(a.out_dir, 'pretrain_pairs.csv')
    write(pool, p)
    open(os.path.join(a.out_dir, 'pretrain_smiles.txt'), 'w').write(
        '\n'.join(sorted(pool_mols)) + '\n')
    print('pretrain pool: %d pairs over %d molecules from %d targets'
          % (len(pool), len(pool_mols), len(chosen)))
    print('  %d pairs dropped for touching an evaluation molecule (target exclusion alone would '
          'have leaked them)' % skipped_mol)
    assert not (pool_mols & eval_mols), 'pretrain pool shares molecules with the evaluation sets'

    json.dump({'targets': out, 'pretrain': {'pairs': len(pool), 'molecules': len(pool_mols),
                                            'target_ids': chosen},
               'source': os.path.relpath(a.shared, ROOT)},
              open(os.path.join(a.out_dir, 'manifest.json'), 'w'), indent=1)
    print('wrote %s' % os.path.relpath(a.out_dir, ROOT))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
