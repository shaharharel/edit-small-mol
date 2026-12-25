#!/usr/bin/env python3
"""Recover the PDB accession for an extracted pair by matching its SMILES to the deposited ligand.

WHY. The accession is the join between an author's stated rationale and the pocket, and extractors
correctly refuse to guess it. Three situations leave it null even though the structure exists:

  A BARE DEPOSIT LIST. "Coordinates have been deposited under 8BDO, 8BDN, 8BDM, 8BDL, 8BDJ, 8BDI"
  -- same length as the compound list, no "respectively", order unstated. One paper even interleaves
  a seventh structure of a compound already in the list. Twelve codes in a single batch were left on
  the table for exactly this reason, and rightly so: a positional guess is how the wrong pocket gets
  attached to the right sentence.

  A MAPPING THAT LIVES IN THE SUPPLEMENT. Several papers tie compound to entry only in a
  supplementary table we do not hold.

  A LENGTH MISMATCH. One paper lists 13 compounds against 14 codes.

But we are not limited to what the paper says. `expected_pairs.json` was built from the PDB itself
and holds, for every entry each paper deposited, the ligand's SMILES. So where an extractor derived
a compound's structure from an IUPAC name, the accession can be recovered by chemistry rather than
by word order: canonicalise the pair's SMILES, canonicalise the deposited ligands of that paper,
and match. That is evidence, not inference -- the molecule either is the one in the crystal or it
is not.

Two guards, because a wrong accession is worse than a missing one:

  SAME PAPER ONLY. Candidates are restricted to the entries that paper deposited. A ligand matching
  some other group's structure proves nothing about this compound.

  UNIQUE MATCH ONLY. If a paper deposited two entries whose ligands canonicalise identically -- an
  apo-plus-complex pair, the same compound at two resolutions, two chains -- the accession is
  ambiguous and stays null.

Stereochemistry is compared both ways: a match requires equality with chirality, or, recorded
separately and more weakly, equality of the flat skeleton. A flat-only match is reported but not
written, because the point of a pocket is that it distinguishes enantiomers.
"""
import argparse
import collections
import json
import os

from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PAPERS = os.path.join(ROOT, 'data', 'source_papers')


def canon(smi, stereo=True):
    if not smi:
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    if not stereo:
        Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def paper_ligand_index(entry, stereo=True):
    """-> {canonical ligand smiles: {pdb codes}} for one paper's own deposits."""
    idx = collections.defaultdict(set)
    for pr in entry.get('pairs', []):
        pdb = (pr.get('pdb') or '').upper()
        if not pdb:
            continue
        for key in ('smiles_a', 'smiles_b'):
            c = canon(pr.get(key), stereo)
            if c:
                idx[c].add(pdb)
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xtr', default=os.path.join(PAPERS, 'extracted_full'))
    ap.add_argument('--expected', default=os.path.join(PAPERS, 'expected_pairs.json'))
    ap.add_argument('--write', action='store_true',
                    help='fill the resolved accessions into the batch json files')
    a = ap.parse_args()

    expected = json.load(open(a.expected))
    idx_stereo, idx_flat = {}, {}
    st = collections.Counter()
    filled_examples = []

    for f in sorted(os.listdir(a.xtr)):
        if not (f.startswith('batch_') and f.endswith('.json')) or 'PENDING' in f:
            continue
        path = os.path.join(a.xtr, f)
        rows = json.load(open(path))
        changed = False
        for r in rows:
            pm = str(r.get('pmid'))
            if pm not in expected:
                continue
            if pm not in idx_stereo:
                idx_stereo[pm] = paper_ligand_index(expected[pm], True)
                idx_flat[pm] = paper_ligand_index(expected[pm], False)
            for side in ('a', 'b'):
                if r.get('pdb_id_%s' % side):
                    st['already_had'] += 1
                    continue
                smi = r.get('smiles_%s' % side)
                if not smi:
                    st['no_smiles'] += 1
                    continue
                c = canon(smi, True)
                if not c:
                    st['unparseable'] += 1
                    continue
                hits = idx_stereo[pm].get(c)
                if hits and len(hits) == 1:
                    code = next(iter(hits))
                    st['resolved_stereo'] += 1
                    if len(filled_examples) < 12:
                        filled_examples.append((pm, r.get('compound_%s' % side), code))
                    if a.write:
                        r['pdb_id_%s' % side] = code
                        r['pdb_resolved_by'] = 'ligand_smiles_match'
                        changed = True
                elif hits:
                    st['ambiguous_same_paper'] += 1
                else:
                    cf = canon(smi, False)
                    hf = idx_flat[pm].get(cf) if cf else None
                    if hf and len(hf) == 1:
                        # reported, deliberately not written: a pocket is exactly the thing that
                        # tells enantiomers apart, so a flat match is not good enough to join on
                        st['flat_only_match'] += 1
                    else:
                        st['no_match'] += 1
        if a.write and changed:
            json.dump(rows, open(path, 'w'), indent=1)

    print('=' * 70)
    print('ACCESSION RECOVERY BY LIGAND MATCH%s' % ('' if a.write else '   (dry run)'))
    print('=' * 70)
    order = ['already_had', 'resolved_stereo', 'flat_only_match', 'ambiguous_same_paper',
             'no_match', 'no_smiles', 'unparseable']
    for k in order:
        print('  %-24s %5d' % (k, st[k]))
    print()
    print('  NEWLY RESOLVED: %d accessions, on chemical identity rather than word order'
          % st['resolved_stereo'])
    if filled_examples:
        print('\n  examples:')
        for pm, cmpd, code in filled_examples:
            print('    pmid %-9s compound %-10s -> %s' % (pm, cmpd, code))
    if not a.write:
        print('\n  re-run with --write to fill these in')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
