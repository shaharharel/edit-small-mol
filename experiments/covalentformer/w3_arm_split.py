#!/usr/bin/env python
"""Split W3's exact-match recovery by PROMPT ARM, to separate aim from coverage.

    python experiments/covalentformer/w3_arm_split.py --gens pass1=A.jsonl rand1=B.jsonl ...

THE QUESTION. Pass 2 rewrites the prompt -- same molecule, same pocket, randomised SMILES traversal,
contact table relabelled -- and it found 24 real ChEMBL compounds that pass 1 never found. That
looks like a win for rewriting, but there is a confound: pass 2 also emits MORE DISTINCT MOLECULES
per prompt (3,911/499 against 3,354/476). A method that simply samples more of chemical space will
hit more real compounds without aiming any better. This script separates the two by reporting, per
arm, both the raw hit count AND the hit rate per distinct molecule proposed. Only the second is a
statement about aim.

THE DEDUPE KEY IS PER ARM, DELIBERATELY. Keying on `gen_smiles` alone would merge a molecule that
two arms both found and make the arms look more similar than they are; keying on
`(pair, arm, gen_smiles)` counts each arm's own distinct proposals, which is what a per-arm rate
needs. The cross-arm overlap is then computed separately and reported as its own number.

WHAT COUNTS AS A HIT. The generated molecule's InChIKey appears in ChEMBL's
`compound_structures.standard_inchi_key`. Two refinements, because the headline number is easy to
overstate:

  a STEREO-ONLY match is not an edit. An InChIKey encodes stereochemistry, so assigning a
  configuration to a centre the input left unspecified produces a different key and reads as an
  exact match to a different real compound -- while the flat structure is unchanged. Those are
  counted and reported separately, never folded into the headline.

  SAME-TARGET is reported alongside ANY-TARGET. Matching against all of ChEMBL is the right screen
  (restricting to the curated series is what undercounted the matches at 30), but a compound that
  exists only as an unrelated target's ligand is a weaker case than one measured against the
  programme's own protein.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
from collections import defaultdict

DB = os.path.expanduser('~/.data/chembl/36/chembl_36.db')


def load(path):
    """Yield parsed rows, tolerating a partial trailing line from a mid-write copy."""
    bad = 0
    with open(path) as fh:
        for line in fh:
            try:
                yield json.loads(line)
            except ValueError:
                bad += 1
    if bad:
        print('  (%s: %d partial line(s) skipped)' % (os.path.basename(path), bad))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', nargs='+', required=True,
                    help='arm=path pairs; several paths may share one arm name')
    ap.add_argument('--db', default=DB)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')

    # arm -> {prompt keys}, arm -> {inchikey -> (gen_smiles, pair, target)}
    prompts = defaultdict(set)
    mols = defaultdict(dict)
    inputs = {}                       # pair -> input flat smiles, for the stereo guard
    targets = {}                      # pair -> target chembl id
    n_gen = defaultdict(int)
    n_valid = defaultdict(int)

    for spec in a.gens:
        arm, _, path = spec.partition('=')
        assert path, 'expected arm=path, got %r' % spec
        for r in load(path):
            pair = r.get('pair')
            prompts[arm].add((pair, r.get('cofold'), r.get('pose_sample'), r.get('bond_mode')))
            targets[pair] = r.get('target')
            if pair not in inputs:
                mi = Chem.MolFromSmiles(r.get('input_smiles') or '')
                if mi is not None:
                    inputs[pair] = Chem.MolToSmiles(mi, isomericSmiles=False)
            for g in r.get('generations') or []:
                smi = g.get('gen_smiles') or ''
                n_gen[arm] += 1
                m = Chem.MolFromSmiles(smi)
                if m is None:
                    continue
                n_valid[arm] += 1
                key = Chem.MolToInchiKey(m)
                if not key:
                    continue
                mols[arm].setdefault(key, (Chem.MolToSmiles(m), pair, r.get('target')))

    con = sqlite3.connect('file:%s?mode=ro' % a.db, uri=True)
    cur = con.cursor()

    def lookup(keys):
        """inchikey -> (chembl_id, pref_name) for the keys ChEMBL knows."""
        found = {}
        keys = list(keys)
        for i in range(0, len(keys), 800):
            chunk = keys[i:i + 800]
            q = ('SELECT cs.standard_inchi_key, md.chembl_id, md.pref_name '
                 'FROM compound_structures cs JOIN molecule_dictionary md '
                 'ON md.molregno = cs.molregno WHERE cs.standard_inchi_key IN (%s)'
                 % ','.join('?' * len(chunk)))
            for k, cid, name in cur.execute(q, chunk):
                found[k] = (cid, name)
        return found

    def same_target(cid, tgt):
        if not tgt:
            return False
        r = cur.execute(
            'SELECT 1 FROM activities act '
            'JOIN assays ass ON ass.assay_id = act.assay_id '
            'JOIN molecule_dictionary md ON md.molregno = act.molregno '
            'JOIN target_dictionary td ON td.tid = ass.tid '
            'WHERE md.chembl_id = ? AND td.chembl_id = ? LIMIT 1', (cid, tgt)).fetchone()
        return r is not None

    hits = {}                          # arm -> {key -> dict}
    for arm in mols:
        found = lookup(mols[arm])
        rows = {}
        for k, (cid, name) in found.items():
            smi, pair, tgt = mols[arm][k]
            m = Chem.MolFromSmiles(smi)
            flat = Chem.MolToSmiles(m, isomericSmiles=False) if m is not None else None
            rows[k] = {'chembl_id': cid, 'pref_name': name, 'gen_smiles': smi, 'pair': pair,
                       'target': tgt,
                       'stereo_only': flat is not None and flat == inputs.get(pair),
                       'same_target': same_target(cid, tgt)}
        hits[arm] = rows

    print('\n%-8s %8s %9s %9s %8s %7s %8s %9s' % (
        'arm', 'prompts', 'gens', 'distinct', 'hits', 'stereo', 'same-tgt', 'hits/1k'))
    print('-' * 74)
    for arm in sorted(mols):
        h = hits[arm]
        real = [v for v in h.values() if not v['stereo_only']]
        st = len(h) - len(real)
        same = sum(1 for v in real if v['same_target'])
        d = len(mols[arm])
        print('%-8s %8d %9d %9d %8d %7d %8d %9.2f' % (
            arm, len(prompts[arm]), n_gen[arm], d, len(real), st, same,
            1000.0 * len(real) / max(1, d)))

    # overlap: which real compounds only one arm ever reached
    arms = sorted(mols)
    sets = {k: {x for x, v in hits[k].items() if not v['stereo_only']} for k in arms}
    print('\ncross-arm overlap (real matches only)')
    for k in arms:
        others = set().union(*[sets[j] for j in arms if j != k]) if len(arms) > 1 else set()
        only = sets[k] - others
        print('  %-8s %4d matches, %4d found by NO other arm' % (k, len(sets[k]), len(only)))
    union = set().union(*sets.values()) if sets else set()
    print('  %-8s %4d' % ('UNION', len(union)))

    if a.out:
        payload = {arm: hits[arm] for arm in hits}
        payload['_summary'] = {arm: {'prompts': len(prompts[arm]), 'gens': n_gen[arm],
                                     'valid': n_valid[arm], 'distinct': len(mols[arm])}
                               for arm in mols}
        json.dump(payload, open(a.out, 'w'), indent=1)
        print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
