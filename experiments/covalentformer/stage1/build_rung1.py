#!/usr/bin/env python
"""Rung 1 of the LLM ladder: NL-framed covalent pre->post adduct examples from ChEMBL.

SCOPE, STAMPED SO IT IS NEVER QUOTED WRONG. ChEMBL 36 yields 154,249 warhead-bearing molecules
and 158,889 warhead matches -- 6.3x short of the plan's ~1e6. The target is reached on the
NUCLEOPHILE axis: each electrophile is reacted with every nucleophile its warhead class actually
reacts with. That is real chemistry (a Cys adduct and a Lys adduct are different molecules, and
nucleophile identity is a field in the reaction state CovRXN consumes) but it means rung 1 is
~159k DISTINCT ELECTROPHILES seen under several partners, NOT 1e6 distinct molecules.

EVERY PRODUCT IS COMPUTED BY A VERIFIED MECHANISM. stage1/rxn_rules.py asserts each rule against
a hand-checked substrate at import. The first version of those rules let the nucleophile attack
through its methyl CARBON instead of its heteroatom; the checks caught it before any row was
written. Rules are re-verified here at startup so the corpus cannot be built from a broken file.
"""
from __future__ import annotations
import os, sys, json, sqlite3, argparse, collections, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rdkit import Chem, RDLogger                                    # noqa: E402
RDLogger.DisableLog('rdApp.*')
import rxn_rules as R                                               # noqa: E402

PAT = {k: Chem.MolFromSmarts(v) for k, v in {
    'acrylamide':      '[CX3;H2]=[CX3;H1][CX3](=O)[NX3]',
    'vinyl_sulfone':   '[CX3;H2]=[CX3;H1][SX4](=O)(=O)',
    'chloroacetamide': '[Cl][CX4;H2][CX3](=O)[NX3]',
    'nitrile':         '[NX1]#[CX2][CX4]',
    'epoxide':         '[CX4;R]1[OX2;R][CX4;R]1',
    'aldehyde':        '[CX3;H1](=O)[#6]',
    'sulfonyl_F':      '[SX4](=O)(=O)[F]',
    'alpha_keto_amide': '[CX3](=O)[CX3](=O)[NX3]',
    'propiolamide':    '[CX2;H1]#[CX2][CX3](=O)[NX3]',
    'acrylate':        '[CX3]=[CX3][CX3](=O)[OX2]',
}.items()}

RES = {'CYS': 'cysteine thiol', 'SER': 'serine hydroxyl', 'THR': 'threonine hydroxyl',
       'TYR': 'tyrosine phenol', 'LYS': 'lysine amine', 'HIS': 'histidine imidazole'}
MECH = {'acrylamide': 'conjugate (Michael) addition', 'acrylate': 'conjugate (Michael) addition',
        'vinyl_sulfone': 'conjugate (Michael) addition',
        'propiolamide': 'conjugate addition to the alkyne',
        'chloroacetamide': 'SN2 displacement of chloride',
        'sulfonyl_F': 'sulfonylation with loss of fluoride',
        'nitrile': 'reversible addition to the nitrile',
        'aldehyde': 'reversible addition to the carbonyl',
        'alpha_keto_amide': 'addition to the ketone carbonyl',
        'epoxide': 'epoxide ring opening'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', default='../../data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--out', default='data/ladder/rung1.jsonl')
    ap.add_argument('--max-len', type=int, default=200)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--seed', type=int, default=20260921)
    a = ap.parse_args()
    random.seed(a.seed)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    nok = sum(1 for wh, smi, nuc, _ in R.CHECKS if R.react(wh, smi, nuc))
    print('rule self-check at startup: %d/%d' % (nok, len(R.CHECKS)))
    assert nok == len(R.CHECKS), 'rules do not verify; refusing to build a corpus'

    con = sqlite3.connect(a.db)
    q = 'SELECT canonical_smiles FROM compound_structures WHERE canonical_smiles IS NOT NULL'
    n = written = 0
    per_wh = collections.Counter(); per_nuc = collections.Counter(); fails = collections.Counter()
    seen_pairs = set()
    with open(a.out, 'w') as fo:
        for (smi,) in con.execute(q):
            n += 1
            if a.limit and n > a.limit:
                break
            if len(smi) > a.max_len:
                continue
            m = Chem.MolFromSmiles(smi)
            if m is None:
                continue
            for wh, pat in PAT.items():
                if wh not in R.RULES or not m.HasSubstructMatch(pat):
                    continue
                for nuc in R.RULES[wh][1]:
                    prod = R.react(wh, smi, nuc)
                    if prod is None:
                        fails[wh + ':' + nuc] += 1
                        continue
                    key = (smi, wh, nuc)
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    fo.write(json.dumps({
                        'instruction': ('A covalent inhibitor bearing a %s warhead reacts with the '
                                        '%s of its target protein by %s. Give the product.'
                                        % (wh.replace('_', ' '), RES[nuc], MECH[wh])),
                        'input': smi, 'output': prod,
                        'warhead': wh, 'nucleophile': nuc, 'mechanism': MECH[wh]}) + '\n')
                    written += 1
                    per_wh[wh] += 1; per_nuc[nuc] += 1
            if n % 250000 == 0:
                print('  scanned %d  written %d' % (n, written), flush=True)
    print('\nscanned %d | WROTE %d rung-1 examples -> %s' % (n, written, a.out))
    print('distinct electrophiles: %d' % len({k[0] for k in seen_pairs}))
    print('per warhead: %s' % dict(per_wh.most_common()))
    print('per nucleophile: %s' % dict(per_nuc.most_common()))
    print('rule misses (substructure matched but transform failed): %d'
          % sum(fails.values()))


if __name__ == '__main__':
    main()
