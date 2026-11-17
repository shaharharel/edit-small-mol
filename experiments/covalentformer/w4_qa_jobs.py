#!/usr/bin/env python
"""QA the W4 cofold jobs BEFORE the GPU time is spent: does each molecule get its REAL pocket?

    python experiments/covalentformer/w4_qa_jobs.py --job-dir data/w4_cofold \
        --queue data/w4_pairs/w4_cofold_queue.csv --seqs data/w4_pairs/w4_target_seqs.json

Every check here answers a specific way the batch could be confidently wrong, which is worse than
crashing: a wrong pocket produces a well-formed contact table that no downstream step can question.

  1 YAML <-> QUEUE IDENTITY. Each emitted YAML must carry exactly the anchor SMILES and the target
    sequence its queue row names. A single off-by-one in the chunk writer would pair real molecules
    with real proteins in the wrong combination, and nothing downstream would ever notice.

  2 SEQUENCE INTEGRITY. The sequence must be plain one-letter residues and the same length as the
    source record. A truncated or placeholder sequence folds into a plausible-looking protein that
    is not the target.

  3 TARGET TYPE -- the real scientific risk. A ChEMBL target id can be a PROTEIN COMPLEX or a
    protein FAMILY, not one chain. We took the LONGEST component sequence per target, so for a
    complex the cofold is missing its partner subunits and any site at a subunit interface is
    fabricated. For a family ('SELECTIVITY GROUP' etc.) the measured activity is not attributable
    to the single sequence we fold at all. Both are reported per target AND weighted by how many
    pairs ride on them, because a bad target carrying 400 pairs matters 400 times more than one
    carrying 3.

  4 MSA PROVENANCE. The bulk YAMLs point at $HOME/w4_msa/<target>.csv, which the driver fills by
    stripping boltz's '_0' suffix off the seed record id. If that naming assumption is wrong the
    jobs would silently run against ANOTHER protein's alignment -- the worst failure in the set,
    since it degrades the fold without erroring. --msa-dir checks a real harvested directory: the
    first sequence of an MSA CSV must equal the target's own sequence.

  5 LIGAND IS ACTUALLY IN A POCKET (--cif). An unconstrained cofold can park the ligand on the
    surface or in solvent. For a finished structure this reports how many protein residues sit
    within 4.0 A of the ligand; a single-digit count means there is no pocket to describe and the
    prompt's contact table would be empty or misleading.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sqlite3
from collections import Counter, defaultdict

DB = os.path.expanduser('~/.data/chembl/36/chembl_36.db')
AA = set('ACDEFGHIKLMNPQRSTVWYXBZUO')


def parse_yaml(path):
    """Minimal reader for the fixed shape we emit: one protein, one ligand, optional msa."""
    seq = smi = msa = None
    with open(path) as fh:
        for line in fh:
            s = line.strip()
            if s.startswith('sequence:'):
                seq = s.split(':', 1)[1].strip()
            elif s.startswith('smiles:'):
                smi = s.split(':', 1)[1].strip().strip("'")
            elif s.startswith('msa:'):
                msa = s.split(':', 1)[1].strip()
    return seq, smi, msa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--job-dir', default='data/w4_cofold')
    ap.add_argument('--queue', default='data/w4_pairs/w4_cofold_queue.csv')
    ap.add_argument('--seqs', default='data/w4_pairs/w4_target_seqs.json')
    ap.add_argument('--db', default=DB)
    ap.add_argument('--msa-dir', default=None,
                    help='a directory of harvested <target>.csv MSAs to verify')
    ap.add_argument('--cif', default=None, help='a finished structure to check for a real pocket')
    a = ap.parse_args()

    import pandas as pd

    q = pd.read_csv(a.queue)
    seqs = json.load(open(a.seqs))
    fail = Counter()

    # ---- 1 + 2: every YAML against its queue row ----
    by_key = {}
    for _, r in q.iterrows():
        by_key['%s__%s' % (r.anchor_id, r.target_chembl_id)] = (r.anchor_smiles,
                                                                r.target_chembl_id)
    yamls = sorted(glob.glob(os.path.join(a.job_dir, 'm*', 'chunk_*', '*.yaml')))
    print('bulk YAMLs found %d ; queue rows %d' % (len(yamls), len(q)))
    checked = 0
    for p in yamls:
        name = os.path.basename(p)[:-5]
        exp = by_key.get(name)
        if exp is None:
            fail['yaml not in queue'] += 1
            continue
        seq, smi, msa = parse_yaml(p)
        exp_smi, tgt = exp
        if smi != exp_smi:
            fail['SMILES mismatch'] += 1
        if seq != seqs[tgt]['seq']:
            fail['sequence mismatch'] += 1
        if not seq or set(seq.upper()) - AA:
            fail['sequence not plain residues'] += 1
        if msa != '$HOME/w4_msa/%s.csv' % tgt:
            fail['msa path mismatch'] += 1
        checked += 1
    print('checked %d YAMLs against the queue' % checked)
    if fail:
        for k, v in fail.most_common():
            print('  FAIL %-32s %d' % (k, v))
    else:
        print('  OK: every YAML carries its own anchor SMILES, target sequence and MSA path')

    # ---- 3: target type, weighted by pairs at risk ----
    tg = sorted(q.target_chembl_id.unique())
    con = sqlite3.connect('file:%s?mode=ro' % a.db, uri=True)
    cur = con.cursor()
    ttype, ncomp = {}, {}
    for i in range(0, len(tg), 800):
        c = tg[i:i + 800]
        for cid, tt, n in cur.execute(
                'SELECT td.chembl_id, td.target_type, COUNT(DISTINCT tc.component_id) '
                'FROM target_dictionary td LEFT JOIN target_components tc ON tc.tid = td.tid '
                'WHERE td.chembl_id IN (%s) GROUP BY td.chembl_id' % ','.join('?' * len(c)), c):
            ttype[cid] = tt
            ncomp[cid] = n
    pairs_by_t = q.groupby('target_chembl_id').n_pairs.sum()
    print('\nTARGET TYPE (targets / pairs riding on them)')
    agg = defaultdict(lambda: [0, 0])
    for t in tg:
        k = ttype.get(t, 'UNKNOWN')
        agg[k][0] += 1
        agg[k][1] += int(pairs_by_t.get(t, 0))
    for k, (nt, npr) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
        mark = '' if k == 'SINGLE PROTEIN' else '   <-- single-chain cofold is QUESTIONABLE'
        print('  %-24s %4d targets %8d pairs%s' % (k, nt, npr, mark))
    multi = [t for t in tg if ncomp.get(t, 1) > 1]
    print('\n  targets with >1 protein component: %d  (%d pairs)'
          % (len(multi), int(pairs_by_t.reindex(multi).fillna(0).sum())))
    if multi:
        print('  worst by pairs:')
        for t in sorted(multi, key=lambda x: -pairs_by_t.get(x, 0))[:6]:
            print('    %-14s %-22s %2d components  %5d pairs'
                  % (t, ttype.get(t), ncomp[t], int(pairs_by_t.get(t, 0))))

    # ---- 4: harvested MSAs really belong to their target ----
    if a.msa_dir:
        print('\nMSA PROVENANCE in %s' % a.msa_dir)
        n_ok = n_bad = n_miss = 0
        for t in tg:
            p = os.path.join(a.msa_dir, '%s.csv' % t)
            if not os.path.exists(p):
                n_miss += 1
                continue
            first = None
            with open(p) as fh:
                for row in csv.reader(fh):
                    if not row:
                        continue
                    cand = max(row, key=len).strip().upper().replace('-', '')
                    if len(cand) > 30 and not (set(cand) - AA):
                        first = cand
                        break
            if first and first == seqs[t]['seq'].upper():
                n_ok += 1
            else:
                n_bad += 1
                if n_bad <= 3:
                    print('  MISMATCH %s: msa query seq != target sequence' % t)
        print('  verified %d, MISMATCHED %d, not yet harvested %d' % (n_ok, n_bad, n_miss))

    # ---- 5: is the ligand in a pocket at all ----
    if a.cif:
        lig, res = [], defaultdict(list)
        with open(a.cif) as fh:
            for line in fh:
                if not (line.startswith('ATOM') or line.startswith('HETATM')):
                    continue
                f = line.split()
                if len(f) < 13 or f[2] == 'H':
                    continue
                try:
                    xyz = (float(f[10]), float(f[11]), float(f[12]))
                except ValueError:
                    continue
                if f[5] in ('LIG', 'LIG1', 'UNK') or f[6] == 'B':
                    lig.append(xyz)
                else:
                    res[(f[5], f[6])].append(xyz)
        near = 0
        for k, atoms in res.items():
            if any((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2 < 16.0
                   for ax, ay, az in atoms for bx, by, bz in lig):
                near += 1
        print('\nPOCKET CHECK %s' % os.path.basename(a.cif))
        print('  ligand heavy atoms %d ; protein residues within 4.0 A: %d' % (len(lig), near))
        print('  %s' % ('OK: a real pocket' if near >= 10 else
                        'SUSPECT: too few contacts to describe a pocket'))
    return 1 if fail else 0


if __name__ == '__main__':
    raise SystemExit(main())
