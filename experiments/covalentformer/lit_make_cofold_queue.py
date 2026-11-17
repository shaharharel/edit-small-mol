#!/usr/bin/env python
"""Which complexes have to be cofolded before the literature triplets can be pocket-conditioned?

A COMPLEX, NOT A POCKET. The contact table that conditions M is ligand-specific and per-atom:
it says which residue sits how far from which atom of THIS molecule. A target-level pocket is
not enough, so the unit of work is (input molecule, target) -- one Boltz job each -- and a
target we already have a structure for buys nothing for a ligand we have never folded.

ORDER BY PAIRS UNLOCKED. Each complex unlocks every literature pair whose INPUT it is, so the
queue is sorted by that count. The head of the list is worth many times the tail: this is what
makes a partial run a usable dataset rather than a random sample.

WE DO NOT RECOMPUTE. Two inventories are subtracted before ranking: complexes already carrying
a contact table in the training corpora, and complexes already queued in the w4 bundle (which
will be folded by the same machines). Both are matched on CANONICAL SMILES plus target, since
the literature SMILES come from ChEMBL and the corpora ones from our own pipelines.

SEQUENCES COME FROM CHEMBL ITSELF, with the length cap made explicit -- an earlier run silently
dropped every job over 1,187 residues, which removed all of EGFR. Anything over the cap is
written to a separate file rather than disappearing.

  python experiments/covalentformer/lit_make_cofold_queue.py \
      --pairs <v53_pairs.csv> --out data/lit_cofold/lit_cofold_queue.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import sqlite3
import sys

from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')


def canon(smi):
    m = Chem.MolFromSmiles(smi or '')
    return Chem.MolToSmiles(m) if m else None


def chembl_sequences(db, targets):
    """target_chembl_id -> sequence, taking the longest component of a multi-component target."""
    cx = sqlite3.connect(db)
    out = {}
    for t in targets:
        rows = cx.execute(
            "SELECT cs.sequence FROM target_dictionary td "
            "JOIN target_components tc ON tc.tid = td.tid "
            "JOIN component_sequences cs ON cs.component_id = tc.component_id "
            "WHERE td.chembl_id = ? AND cs.sequence IS NOT NULL", (t,)).fetchall()
        if rows:
            out[t] = max((r[0] for r in rows), key=len)
    cx.close()
    return out


def have_inventory(corpora, queues, have_json=()):
    """(canonical input smiles, target) pairs we already hold or have already queued."""
    have = set()
    for path in have_json:
        # a [[smiles, target], ...] dump, so the big corpora can be inventoried once on the
        # machine that holds them instead of being copied down to be read a second time
        for s, t in json.load(open(path)):
            c = canon(s)
            if c and t:
                have.add((c, t))
    for path in corpora:
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            s, t = canon(r.get('input_smiles')), r.get('target_chembl_id') or r.get('target')
            if s and t:
                have.add((s, t))
    for path in queues:
        for r in csv.DictReader(open(path)):
            s, t = canon(r.get('anchor_smiles')), r.get('target_chembl_id')
            if s and t:
                have.add((s, t))
    return have


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True, help='v5.3 resolved pairs CSV')
    ap.add_argument('--out', default='data/lit_cofold/lit_cofold_queue.csv')
    ap.add_argument('--chembl-db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--corpus', action='append', default=[],
                    help='jsonl corpora whose rows already carry a contact table')
    ap.add_argument('--have-json', action='append', default=[],
                    help='[[smiles, target], ...] dumps of complexes already holding a table')
    ap.add_argument('--queued', action='append', default=[],
                    help='existing cofold queue CSVs (jobs already going to the machines)')
    ap.add_argument('--max-len', type=int, default=1187,
                    help='sequence length cap; over-cap targets go to <out>.over_cap.csv, '
                         'they are NOT silently dropped')
    ap.add_argument('--limit', type=int, default=0, help='keep only the top N complexes')
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.pairs)))
    # a complex unlocks every pair whose INPUT molecule it is
    pairs_per = collections.Counter()
    smi_of = {}
    molid = {}
    for r in rows:
        t = r.get('target_chembl_id')
        c = canon(r.get('mol_a'))
        if not (t and c):
            continue
        pairs_per[(c, t)] += 1
        smi_of[(c, t)] = r['mol_a']
        molid[(c, t)] = r.get('mol_a_id') or 'NA'
    print('literature pairs %d -> %d unique (input, target) complexes over %d targets'
          % (len(rows), len(pairs_per), len({t for _, t in pairs_per})))

    have = have_inventory(a.corpus, a.queued, a.have_json)
    todo = {k: n for k, n in pairs_per.items() if k not in have}
    print('already held or queued: %d complexes (%d pairs); still needed: %d complexes (%d pairs)'
          % (len(pairs_per) - len(todo),
             sum(n for k, n in pairs_per.items() if k in have),
             len(todo), sum(todo.values())))

    seqs = chembl_sequences(a.chembl_db, {t for _, t in todo})
    miss = {t for _, t in todo} - set(seqs)
    print('sequences: %d of %d targets found in ChEMBL; %d targets have none'
          % (len(seqs), len({t for _, t in todo}), len(miss)))

    ranked = sorted(todo.items(), key=lambda kv: -kv[1])
    keep, over, nosq = [], [], []
    for (c, t), n in ranked:
        if t not in seqs:
            nosq.append((c, t, n))
            continue
        row = {'anchor_id': molid[(c, t)], 'anchor_smiles': smi_of[(c, t)],
               'target_chembl_id': t, 'slen': len(seqs[t]), 'n_pairs': n}
        (over if len(seqs[t]) > a.max_len else keep).append(row)

    cum = 0
    for r in keep:
        cum += r['n_pairs']
        r['cum_pairs'] = cum
    total = sum(todo.values())
    if a.limit:
        keep = keep[:a.limit]
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    cols = ['anchor_id', 'anchor_smiles', 'target_chembl_id', 'slen', 'n_pairs', 'cum_pairs']
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(keep)
    with open(a.out + '.over_cap.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, cols[:-1])
        w.writeheader()
        w.writerows(over)
    json.dump({t: {'seq': s} for t, s in seqs.items()},
              open(os.path.join(os.path.dirname(a.out) or '.', 'lit_target_seqs.json'), 'w'))

    print('\nqueued %d jobs covering %d of %d needed pairs (%.1f%%)'
          % (len(keep), keep[-1]['cum_pairs'] if keep else 0, total,
             100.0 * (keep[-1]['cum_pairs'] if keep else 0) / max(total, 1)))
    print('over the %d-residue cap: %d jobs (%d pairs) -> %s.over_cap.csv'
          % (a.max_len, len(over), sum(r['n_pairs'] for r in over), a.out))
    print('no ChEMBL sequence at all: %d jobs (%d pairs) across %d targets'
          % (len(nosq), sum(n for *_, n in nosq), len({t for _, t, _ in nosq})))
    for mark in (500, 1000, 2000, 3000):
        if len(keep) >= mark:
            print('   top %4d jobs -> %5d pairs (%.1f%% of needed)'
                  % (mark, keep[mark - 1]['cum_pairs'],
                     100.0 * keep[mark - 1]['cum_pairs'] / max(total, 1)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
