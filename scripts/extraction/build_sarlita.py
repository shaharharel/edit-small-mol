#!/usr/bin/env python3
"""Build the sarlitA dataset from the version A worker submissions.

NAMING. This is deliberately not called g6. g1-g5 are one data kind -- a one-sentence pocket
rationale per crystallographic analogue pair, differing only by labelling pass or corpus extension.
sarlitA is author-stated rationale mined from the literature: verbatim quotes, compound labels,
IUPAC-derived structures, accessions named in the text. Different provenance, different schema,
different failure modes, so it gets its own namespace and cannot be picked up by a glob meant for
the crystallographic generations.

THREE LABELLERS, MERGED AT FIELD LEVEL, NO CHAIR. g3/g4/g5 ran three labellers then a chair who
adjudicated. That stage does not exist here, and for a first version it is not needed: the task is
extraction rather than judgement, so where one labeller supplies a field and another leaves it null
the non-null value is almost always simply the one who looked harder. Fields are therefore unioned
across the three, and `n_labellers` is retained on every row so a pair found by only one can be
weighted down or held out. Where two labellers give DIFFERENT non-null values for the same field,
the disagreement is recorded in `conflicts` rather than silently resolved.

STRUCTURE ROUTES, IN PRECEDENCE ORDER. A pair needs a structure on both sides to train a generator:

  1. a SMILES an extractor derived from an IUPAC name or explicit description in the text
  2. a label -> SMILES mapping published in the paper's own supplementary table
  3. the deposited ligand of an accession the extractor tied to that compound

Routes 1 and 2 give the molecule; route 3 additionally gives the pocket, which is why an accession
is tracked separately from a structure and never treated as a substitute for one.
"""
import argparse
import collections
import glob
import json
import os
import re

from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PAPERS = os.path.join(ROOT, 'data', 'source_papers')
REASONING = ('explicit_design_intent', 'post_hoc_explanation')
MERGE_FIELDS = ['smiles_a', 'smiles_b', 'structure_source', 'pdb_id_a', 'pdb_id_b',
                'direction_basis', 'reason_type', 'scope', 'series_id', 'transformation',
                'author_reason', 'evidence_quote', 'structural_claim',
                'is_warhead_control', 'is_reactant_product', 'is_masked_warhead',
                'pocket_is_surrogate', 'pdb_from_prior_paper']


def norm(x):
    return re.sub(r'[^a-z0-9]', '', str(x or '').lower())


def canon(s):
    if not s:
        return None
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subs', default=os.path.expanduser(
        '~/Downloads/covalentformer_labelling_task/sar_rationale_v1/submissions'))
    ap.add_argument('--expected', default=os.path.join(PAPERS, 'expected_pairs.json'))
    ap.add_argument('--supplement', default=os.path.join(PAPERS, 'supplement_smiles.json'),
                    help='label -> SMILES tables recovered from the papers supplements')
    ap.add_argument('--out', default=os.path.join(PAPERS, 'sarlitA'))
    ap.add_argument('--batch-size', type=int, default=250)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    exp = json.load(open(a.expected))
    sup = {}
    if os.path.exists(a.supplement):
        for pm, v in json.load(open(a.supplement)).items():
            if isinstance(v, dict) and v.get('labels'):
                sup[pm] = v['labels']
    print('supplement tables available for %d papers' % len(sup))

    # accession -> deposited ligand SMILES, straight out of the PDB-built key
    deposited = collections.defaultdict(dict)
    for pm, v in exp.items():
        for p in (v.get('pairs') or []):
            code = (p.get('pdb') or '').upper()
            for side in 'ab':
                smi = p.get('smiles_%s' % side)
                if code and smi:
                    deposited[pm].setdefault(code, smi)
    print('deposited-ligand structures available for %d papers (%d accessions)'
          % (len(deposited), sum(len(v) for v in deposited.values())))

    per = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(a.subs, '*.json')):
        b = os.path.basename(f)[:-5]
        if '__' not in b:
            continue
        pmid, lab = b.split('__', 1)
        try:
            rows = json.load(open(f))
        except Exception:
            continue
        if isinstance(rows, dict):
            rows = rows.get('pairs') or []
        for r in rows:
            if not isinstance(r, dict):
                continue
            ca, cb = norm(r.get('compound_a')), norm(r.get('compound_b'))
            if ca and cb:
                per[(pmid, ca, cb)].setdefault(lab, r)
    print('distinct pairs across the three labellers: %d' % len(per))

    st = collections.Counter()
    out = []
    for (pmid, ca, cb), subs in per.items():
        row = {'pmid': pmid, 'compound_a': None, 'compound_b': None,
               'n_labellers': len(subs), 'labellers': sorted(subs)}
        conflicts = {}
        for k in MERGE_FIELDS + ['compound_a', 'compound_b']:
            vals = [r.get(k) for r in subs.values() if r.get(k) not in (None, '', 'null')]
            if not vals:
                row.setdefault(k, None)
                continue
            row[k] = vals[0]
            distinct = {str(v) for v in vals}
            if len(distinct) > 1:
                conflicts[k] = sorted(distinct)[:3]
        row['conflicts'] = conflicts

        # ---- structure routes -------------------------------------------------------
        labels = sup.get(pmid) or {}
        for side, lab in (('a', ca), ('b', cb)):
            key = 'smiles_%s' % side
            if row.get(key) and canon(row[key]):
                row['structure_route_%s' % side] = 'text'
                st['struct_text'] += 1
                continue
            cand = labels.get(lab) or labels.get(re.sub(r'[^0-9a-z]', '', str(
                row.get('compound_%s' % side) or '').lower()))
            if cand:
                row[key] = cand
                row['structure_route_%s' % side] = 'supplement'
                st['struct_supplement'] += 1
                continue
            # The extractor tied this compound to an accession, and the deposited ligand of that
            # entry IS the compound's structure -- `expected_pairs.json` was built from the PDB and
            # carries it. This is the authors' own crystallographic evidence, not an inference, so
            # it outranks anything derived from prose. It was the obvious route and sat unused.
            dep = deposited.get(pmid, {}).get((row.get('pdb_id_%s' % side) or '').upper())
            if dep:
                row[key] = dep
                row['structure_route_%s' % side] = 'deposited_ligand'
                st['struct_deposited'] += 1
                continue
            row['structure_route_%s' % side] = None
        row['has_structures'] = bool(row.get('smiles_a') and row.get('smiles_b'))
        row['has_pocket'] = bool(row.get('pdb_id_a'))
        row['paper_accessions'] = (exp.get(pmid, {}).get('pdbs') or [])
        row['is_reasoning'] = row.get('reason_type') in REASONING
        out.append(row)

    st['pairs'] = len(out)
    st['with_structures'] = sum(1 for r in out if r['has_structures'])
    st['with_structures_and_reason'] = sum(1 for r in out
                                           if r['has_structures'] and r['is_reasoning'])
    st['with_pocket'] = sum(1 for r in out if r['has_pocket'])
    st['reasoning'] = sum(1 for r in out if r['is_reasoning'])
    st['with_conflicts'] = sum(1 for r in out if r['conflicts'])

    json.dump(out, open(os.path.join(a.out, 'sarlitA_pairs.json'), 'w'), indent=1)
    # resolver-compatible batches, so resolve_accessions_by_ligand.py can fill accessions
    bdir = os.path.join(a.out, 'batches')
    os.makedirs(bdir, exist_ok=True)
    for i in range(0, len(out), a.batch_size):
        json.dump(out[i:i + a.batch_size],
                  open(os.path.join(bdir, 'batch_%04d.json' % (i // a.batch_size + 1)), 'w'),
                  indent=1)

    print('\n%-34s %6d' % ('distinct pairs', st['pairs']))
    for k in ('reasoning', 'with_structures', 'with_structures_and_reason', 'with_pocket',
              'with_conflicts', 'struct_text', 'struct_supplement'):
        print('%-34s %6d' % (k, st[k]))
    print('\nwrote %s' % os.path.join(a.out, 'sarlitA_pairs.json'))
    print('wrote %d resolver batches to %s' % (len(os.listdir(bdir)), bdir))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
