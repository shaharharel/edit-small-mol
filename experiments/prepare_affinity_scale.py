#!/usr/bin/env python3
"""Cut the MULTI-TARGET absolute-pIC50 set, and the SMILES list g7 must embed to evaluate on it.

    python experiments/prepare_affinity_scale.py --min-mols 500
    python experiments/prepare_affinity_scale.py --min-mols 300 --source full

WHY A SEPARATE CUT FROM prepare_affinity_benchmark.py. That script cut two targets for a DELTA
benchmark and a pretrain pool. This one serves the question that replaced it: the LLM-vs-fingerprint
comparison is run per target and settled by a sign test ACROSS targets, so what matters is how many
independent proteins can be tested, not how many pairs one protein has. BTK alone gave -5.2% MAE at
p=0.002, and a single target cannot distinguish "this representation knows chemistry" from "this
representation knows kinases" -- g7's SFT corpus is kinase-heavy.

ABSOLUTE LABELS DO NOT NEED PAIRS. The pair files are an MMP construction; for absolute prediction
every molecule needs only its own median pIC50 within the target. So the molecule count per target
here is larger than the pair-derived one, and `--source full` reaches the unfiltered 5M-pair
extraction where the shared-pairs filter (pairs present in BOTH within- and cross-assay contexts)
has not already thinned the molecules.

THE OUTPUT IS SIZED BY GPU TIME, NOT BY DISK. Every molecule costs one forward pass through a 14B
model, measured at about 1.2 s on one A100, and that machine is preemptible. The printed estimate is
the number to decide on before launching, which is why the SMILES list is written separately from
the labels: embedding is the expensive, resumable half.
"""
import argparse
import collections
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES = {
    'shared': os.path.join(ROOT, 'data', 'overlapping_assays', 'extracted',
                           'shared_pairs_deduped.csv'),
    'full': os.path.join(ROOT, 'data', 'overlapping_assays', 'extracted',
                         'overlapping_assay_pairs_minimal_mmp.csv'),
}
# MEASURED, 2026-10-30: 3,216 molecules in 177 s on one A100-40GB at batch 16, including model
# load -- 0.055 s/molecule. An earlier docstring in prepare_affinity_benchmark.py asserted "about
# 1.2 s a molecule", which was an unverified guess and wrong by ~20x; it had made the 88-target
# scale-up look like a 12.7 h job when it is closer to 35 minutes. Embedding is NOT the bottleneck.
SEC_PER_MOL = 0.055


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default='shared', choices=sorted(SOURCES))
    ap.add_argument('--min-mols', type=int, default=500)
    ap.add_argument('--within-only', action='store_true', default=True)
    ap.add_argument('--have', action='append', default=[],
                    help='an existing g7 npz; its molecules are excluded from the embed list')
    ap.add_argument('--out-dir', default=os.path.join(ROOT, 'data', 'affinity_bench'))
    a = ap.parse_args()

    path = SOURCES[a.source]
    csv.field_size_limit(10 ** 7)
    # (target, smiles) -> list of values, so a molecule measured in several assays of the same
    # target collapses to one label by median rather than appearing twice with different numbers
    vals = collections.defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            if a.within_only and str(r.get('is_within_assay')).lower() not in ('true', '1'):
                continue
            t = r['target_chembl_id']
            for ms, vs in (('mol_a', 'value_a'), ('mol_b', 'value_b')):
                v = r.get(vs)
                if v in (None, ''):
                    continue
                try:
                    vals[(t, r[ms])].append(float(v))
                except ValueError:
                    continue

    per_target = collections.defaultdict(list)
    for (t, s), vs in vals.items():
        vs = sorted(vs)
        per_target[t].append((s, vs[len(vs) // 2] if len(vs) % 2 else
                              0.5 * (vs[len(vs) // 2 - 1] + vs[len(vs) // 2])))

    keep = {t: rows for t, rows in per_target.items() if len(rows) >= a.min_mols}
    print('source %s: %d targets, %d with >=%d molecules'
          % (a.source, len(per_target), len(keep), a.min_mols))

    os.makedirs(a.out_dir, exist_ok=True)
    out_csv = os.path.join(a.out_dir, 'multitarget_%s_min%d.csv' % (a.source, a.min_mols))
    mols = set()
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['target_chembl_id', 'smiles', 'y'])
        for t in sorted(keep, key=lambda k: -len(keep[k])):
            for s, y in sorted(keep[t]):
                w.writerow([t, s, '%.4f' % y])
                mols.add(s)
    print('wrote %s  (%d target-molecule rows, %d distinct molecules)'
          % (os.path.relpath(out_csv, ROOT), sum(len(v) for v in keep.values()), len(mols)))

    have = set()
    for p in a.have:
        import numpy as np
        have |= set(np.load(p, allow_pickle=True)['smiles'].tolist())
    todo = sorted(mols - have)
    out_smi = os.path.join(a.out_dir, 'multitarget_%s_min%d_to_embed.txt'
                           % (a.source, a.min_mols))
    open(out_smi, 'w').write('\n'.join(todo) + ('\n' if todo else ''))
    print('%d molecules already embedded, %d to go -> %s' % (len(mols & have), len(todo),
                                                             os.path.relpath(out_smi, ROOT)))
    print('estimated g7 embedding time: %.1f h at %.1f s/molecule (one A100, batch 8)'
          % (len(todo) * SEC_PER_MOL / 3600, SEC_PER_MOL))

    json.dump({'source': a.source, 'min_mols': a.min_mols, 'targets': len(keep),
               'rows': sum(len(v) for v in keep.values()), 'molecules': len(mols),
               'already_embedded': len(mols & have), 'to_embed': len(todo),
               'per_target_counts': {t: len(v) for t, v in
                                     sorted(keep.items(), key=lambda kv: -len(kv[1]))}},
              open(os.path.join(a.out_dir, 'multitarget_%s_min%d_manifest.json'
                                % (a.source, a.min_mols)), 'w'), indent=1)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
