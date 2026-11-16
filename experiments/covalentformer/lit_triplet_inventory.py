#!/usr/bin/env python
"""What literature triplets do we actually hold, and what is the ONE thing standing in their way?

WHY THIS EXISTS. The literature corpora have been quoted by four different numbers in four days
-- 9k, 8,802, 7,098, 5k, 3,662, 2,971 -- because each was measured at a different point in a
funnel nobody had written down end to end. This script writes it down once, from the retargeted
triplets, and attributes every lost row to exactly one named filter in a fixed order. Run it
before quoting a dataset size.

WHAT A "TRIPLET" IS HERE. (input molecule, analogue molecule, the author's own reason), plus the
target the assay was run against and the potency delta between the two compounds IN THAT ASSAY.
A triplet is TRAINABLE only if it also has a cofolded pose of the INPUT against THAT target,
because the prompt's contact table is per-ligand-atom and a target-level pocket cannot stand in.

THE COFOLD IS CHECKED ON DISK, not from the `has_cofold` column. That column was written by an
earlier pass and drifts as jobs finish; the pose index here is globbed live and keyed on
(ChEMBL molecule id, target) -- keying on the molecule alone once attached a thrombin pocket to
a factor Xa card.

IT ALSO EMITS THE QUEUE. Every triplet whose ONLY missing piece is the pose is a row we own and
cannot use, so the missing (molecule, target) jobs are written as a cofold queue ranked by pairs
unlocked, in the same CSV shape lit_make_cofold_queue.py produces. Two tiers are written:

  tier A  SINGLE PROTEIN targets. Nothing else is in doubt about these rows.
  tier B  PROTEIN COMPLEX / FAMILY / PPI / CHIMERIC targets for which ChEMBL still gives exactly
          one sequence we can fold. These are recoverable, and they are the only non-single-
          protein rows that are. ORGANISM / CELL-LINE / NON-MOLECULAR / ADMET / TISSUE are not
          proteins at all -- no sequence exists, so no pocket can exist, at any effort.

    python experiments/covalentformer/lit_triplet_inventory.py \
        --queue data/lit_cofold/lit_gap_queue.csv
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

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

# WHICH NON-SINGLE-PROTEIN TARGETS ARE RECOVERABLE, and the two that are not.
#
#   a COMPLEX, a COMPLEX GROUP, a PPI or a CHIMERA names a definite set of chains. ChEMBL gives
#   2-16 sequences for these and Boltz folds multi-chain receptors, so the pocket is buildable --
#   it is simply more work than a single chain, not a different kind of problem.
#
#   a PROTEIN FAMILY does NOT name a protein. ChEMBL gives 2-11 sequences and nothing in the row
#   says which member the paper assayed, so folding one of them is a guess dressed as data. These
#   are recoverable only by going back to the paper, per row. Excluded here on purpose.
#
#   UNCHECKED carries no sequence at all in ChEMBL -- 0 for all 689 rows. Nothing to fold.
FOLDABLE_NON_SP = ('PROTEIN COMPLEX', 'PROTEIN-PROTEIN INTERACTION',
                   'PROTEIN COMPLEX GROUP', 'CHIMERIC PROTEIN')
AMBIGUOUS_NON_SP = ('PROTEIN FAMILY', 'UNCHECKED')


def pose_index():
    """{(chembl molecule id, target chembl id): cif} over every cofold on disk."""
    out = {}
    for p in glob.glob(os.path.join(ROOT, 'data/complexes/*/*/*/*/predictions/*/*_model_0.cif')):
        job = os.path.basename(p)[:-len('_model_0.cif')]
        if '__' in job:
            out.setdefault(tuple(job.split('__', 1)), p)
    return out


def chembl(db, smiles):
    """{canonical smiles: chembl id} and {target: (pref_name, sequence)}."""
    con = sqlite3.connect(db)
    ids = {}
    want = sorted(smiles)
    for i in range(0, len(want), 900):
        c = want[i:i + 900]
        for smi, cid in con.execute(
                'SELECT cs.canonical_smiles, md.chembl_id FROM compound_structures cs '
                'JOIN molecule_dictionary md USING (molregno) '
                'WHERE cs.canonical_smiles IN (%s)' % ','.join('?' * len(c)), c):
            ids.setdefault(smi, cid)
    seqs = collections.defaultdict(set)
    for cid, seq in con.execute(
            'SELECT td.chembl_id, cs.sequence FROM target_dictionary td '
            'JOIN target_components tc USING (tid) '
            'JOIN component_sequences cs USING (component_id) WHERE cs.sequence IS NOT NULL'):
        seqs[cid].add(seq)
    con.close()
    return ids, {k: sorted(v) for k, v in seqs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--triplets', default='data/lit_triplets/lit_triplets_retargeted.jsonl')
    ap.add_argument('--chembl-db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--queue', default='data/lit_cofold/lit_gap_queue.csv')
    ap.add_argument('--max-len', type=int, default=1187, help='Boltz queue length cap')
    ap.add_argument('--max-heavy', type=int, default=45)
    a = ap.parse_args()

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    import re
    PRESCRIPTIVE = re.compile(r'^\s*(Avoid|Retain|Keep|Preserve|Prefer)\b', re.I)
    KEEPS_BUILDING = re.compile(r'\band (add|vary|test)\b', re.I)

    rows = [json.loads(l) for l in open(os.path.join(ROOT, a.triplets))]
    poses = pose_index()
    ids, seqs = chembl(os.path.join(ROOT, a.chembl_db),
                       {r['input_smiles'] for r in rows if r.get('input_smiles')})
    print('triplets %d | poses on disk %d | molecules resolved to a ChEMBL id %d'
          % (len(rows), len(poses), len(ids)))

    heavy = {}

    def ok_size(smi):
        if smi not in heavy:
            m = Chem.MolFromSmiles(smi or '')
            heavy[smi] = m.GetNumHeavyAtoms() if m else 10 ** 6
        return heavy[smi] <= a.max_heavy

    def funnel(pool, label):
        """Charge every triplet to the first filter it fails, in the builder's own order."""
        t = collections.Counter()
        kept, gap = [], []
        for r in pool:
            smi, tgt = r.get('input_smiles'), r.get('target_chembl_id')
            reason = ' '.join((r.get('reason') or '').split())
            if not reason or not smi or not r.get('analogue_smiles') or not tgt:
                t['1 missing a reason, a SMILES or a target'] += 1
                continue
            if PRESCRIPTIVE.match(reason) and not KEEPS_BUILDING.search(reason):
                t['2 reason forbids what the analogue does'] += 1
                continue
            if '.' in smi or '.' in r['analogue_smiles']:
                t['3 counterion or solvate in a SMILES'] += 1
                continue
            if not ok_size(smi):
                t['4 input larger than a hit-to-lead start'] += 1
                continue
            if (ids.get(smi), tgt) not in poses:
                t['5 NO COFOLD of this molecule against this target'] += 1
                gap.append(r)
                continue
            t['6 TRAINABLE (before the degeneracy cap)'] += 1
            kept.append(r)
        n = sum(t.values())
        print('\n%s: %d triplets' % (label, n))
        for k, v in sorted(t.items()):
            print('  %-50s %6d  %5.1f%%' % (k[2:], v, 100.0 * v / max(1, n)))
        # THE CORPORA THAT ARE ACTUALLY TRAINED were built with every v2 flag off, so the only
        # filter between the target_type gate and the corpus is the cofold. Printed separately
        # because this is the number the report quotes, and the one the queue below moves.
        v1 = sum(1 for r in pool
                 if (ids.get(r.get('input_smiles')), r.get('target_chembl_id')) in poses)
        print('  %-50s %6d  %5.1f%%   <- v1, cofold filter only'
              % ('trainable with NO v2 filters applied', v1, 100.0 * v1 / max(1, n)))
        return kept, gap

    by_type = collections.Counter(r.get('target_type') for r in rows)
    print('\ntarget_type of the assay each triplet came from:')
    for k, v in by_type.most_common():
        mark = 'foldable' if (k == 'SINGLE PROTEIN' or k in FOLDABLE_NON_SP) else '--'
        print('  %-28s %6d   %s' % (k, v, mark))

    sp = [r for r in rows if r.get('target_type') == 'SINGLE PROTEIN']
    print('\ndistinct proteins behind the SINGLE PROTEIN rows: %d'
          % len({r['target_chembl_id'] for r in sp}))

    kept_sp, gap_sp = funnel(sp, 'SINGLE PROTEIN  ("the 9k")')
    pot = [r for r in sp if (r.get('delta_p') or 0) > 0]
    kept_pot, gap_pot = funnel(pot, 'SINGLE PROTEIN and the analogue is MORE potent  ("the 5k")')

    rec = [r for r in rows if r.get('target_type') in FOLDABLE_NON_SP
           and seqs.get(r.get('target_chembl_id') or '')]
    amb = [r for r in rows if r.get('target_type') in AMBIGUOUS_NON_SP]
    print('\nnon-single-protein, definite chain set (complex/PPI/complex group/chimera): %d'
          % len(rec))
    print('non-single-protein, no usable target (family or UNCHECKED): %d  -- not recoverable '
          'without going back to the paper' % len(amb))
    kept_rec, gap_rec = funnel(rec, 'RECOVERABLE non-single-protein (multi-chain cofold)')

    # ---- the queue: one row per missing (molecule, target), ranked by triplets unlocked.
    # Built from the v1 gap -- every row whose ONLY missing piece is the pose -- not from the
    # v2-filtered gap. The corpora in training are v1, so a row the v2 flags would drop is still
    # a row a pose would make usable today, and leaving it out of the queue would under-fold.
    def v1_gap(pool):
        return [r for r in pool
                if (ids.get(r.get('input_smiles')), r.get('target_chembl_id')) not in poses]

    jobs = collections.defaultdict(lambda: {'pairs': 0, 'potency_pairs': 0})
    tier = {}
    for label, pool in (('A', v1_gap(sp)), ('B', v1_gap(rec))):
        for r in pool:
            cid = ids.get(r['input_smiles'])
            if not cid:
                continue
            k = (cid, r['target_chembl_id'])
            jobs[k]['pairs'] += 1
            jobs[k]['potency_pairs'] += int((r.get('delta_p') or 0) > 0)
            jobs[k]['smiles'] = r['input_smiles']
            tier.setdefault(k, label)

    out, over, nosq = [], [], []
    for (cid, tgt), v in sorted(jobs.items(), key=lambda kv: -kv[1]['pairs']):
        ss = seqs.get(tgt, [])
        row = {'anchor_id': cid, 'anchor_smiles': v['smiles'], 'target_chembl_id': tgt,
               'slen': sum(len(s) for s in ss), 'n_chains': len(ss), 'n_pairs': v['pairs'],
               'potency_pairs': v['potency_pairs'], 'tier': tier[(cid, tgt)]}
        if not ss:
            nosq.append(row)
        elif row['slen'] > a.max_len:
            over.append(row)
        else:
            out.append(row)
    cum = 0
    for r in out:
        cum += r['n_pairs']
        r['cum_pairs'] = cum

    cols = ['anchor_id', 'anchor_smiles', 'target_chembl_id', 'slen', 'n_chains', 'n_pairs',
            'potency_pairs', 'tier', 'cum_pairs']
    path = os.path.join(ROOT, a.queue)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for name, pool in ((path, out), (path + '.over_cap.csv', over),
                       (path + '.no_sequence.csv', nosq)):
        with open(name, 'w', newline='') as fh:
            w = csv.DictWriter(fh, cols, extrasaction='ignore')
            w.writeheader()
            w.writerows(pool)

    print('\nCOFOLD QUEUE  %s' % path)
    print('  foldable now        %4d jobs -> %5d triplets (%d of them potency-gain)'
          % (len(out), sum(r['n_pairs'] for r in out),
             sum(r['potency_pairs'] for r in out)))
    print('    tier A (single protein)  %4d jobs -> %5d triplets'
          % (sum(1 for r in out if r['tier'] == 'A'),
             sum(r['n_pairs'] for r in out if r['tier'] == 'A')))
    print('    tier B (recoverable)     %4d jobs -> %5d triplets'
          % (sum(1 for r in out if r['tier'] == 'B'),
             sum(r['n_pairs'] for r in out if r['tier'] == 'B')))
    print('  over the %d-residue cap %4d jobs -> %5d triplets'
          % (a.max_len, len(over), sum(r['n_pairs'] for r in over)))
    print('  no ChEMBL sequence     %4d jobs -> %5d triplets'
          % (len(nosq), sum(r['n_pairs'] for r in nosq)))
    print('\nIF THE QUEUE RUNS DRY: trainable %d -> %d (9k arm), %d -> %d (5k arm)'
          % (len(kept_sp), len(kept_sp) + sum(r['n_pairs'] for r in out if r['tier'] == 'A'),
             len(kept_pot),
             len(kept_pot) + sum(r['potency_pairs'] for r in out if r['tier'] == 'A')))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
