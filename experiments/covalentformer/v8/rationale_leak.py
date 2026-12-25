#!/usr/bin/env python3
"""Does the rationale NAME the edit, or argue for it?

WHY THIS GATES THE M RESULT. M given this row's rationale reproduces the analogue 60.5% of the
time; given a sibling rationale from the same paper, 1.6%. That proves the rationale decides WHICH
molecule, but two very different things predict exactly that collapse:

  (a) the rationale is a design argument M reasons from, or
  (b) the rationale names the substituent, so building the molecule is transcription.

Both are "molecule-specific". Only (a) is a scientific claim. The 100-paper QA already found 60.7%
of mined reasons are outcome-shaped, so (b) is a live possibility and has to be measured, not
assumed away.

HOW IT IS MEASURED. For each row the edit is the set of functional groups present in the analogue
but not in the input, by SMARTS count, which is direction-aware (an ADDED nitrile and a REMOVED
nitrile are different edits). A row LEAKS when the rationale text names a group the edit added.

WHAT THE NUMBER IS NOT. Naming the group is necessary, not sufficient, for transcription: "add a
fluorine" still leaves the position open, and a paper's series may have one obvious site. So this
is an UPPER bound on transcription, and the un-named remainder is a LOWER bound on rows where M
cannot have simply copied the group out of the text. Both bounds are reported; neither alone is
the answer.
"""
import argparse, collections, json, re
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

# group -> (SMARTS, words that name it in prose)
GROUPS = {
    'fluorine':      ('[F]',                      ('fluor', 'fluoro', '-f ', ' f ')),
    'chlorine':      ('[Cl]',                     ('chlor', 'chloro')),
    'bromine':       ('[Br]',                     ('bromo', 'bromine')),
    'iodine':        ('[I]',                      ('iodo', 'iodine')),
    'trifluoromethyl': ('[CX4]([F])([F])[F]',     ('trifluoromethyl', 'cf3')),
    'nitrile':       ('[NX1]#[CX2]',              ('nitrile', 'cyano', 'carbonitrile')),
    'nitro':         ('[NX3](=O)=O',              ('nitro',)),
    'methoxy':       ('[OX2][CH3]',               ('methoxy', 'ome')),
    'hydroxyl':      ('[OX2H]',                   ('hydroxyl', 'hydroxy', 'alcohol', '-oh')),
    'primary_amine': ('[NX3;H2][CX4,c]',          ('primary amine', 'amino', 'nh2')),
    'carboxamide':   ('[CX3](=O)[NX3]',           ('amide', 'carboxamide', 'carboxylic amide')),
    'carboxylic_acid': ('[CX3](=O)[OX2H]',        ('carboxylic acid', 'carboxyl', 'cooh')),
    'ester':         ('[CX3](=O)[OX2][CX4]',      ('ester',)),
    'sulfonamide':   ('[SX4](=O)(=O)[NX3]',       ('sulfonamide',)),
    'sulfone':       ('[SX4](=O)(=O)[CX4,c]',     ('sulfone', 'sulfonyl')),
    'ketone':        ('[CX3](=O)[CX4,c]',         ('ketone', 'carbonyl')),
    'methyl':        ('[CH3]',                    ('methyl',)),
    'ethyl':         ('[CH2][CH3]',               ('ethyl',)),
    'isopropyl':     ('[CH]([CH3])[CH3]',         ('isopropyl', 'ipr')),
    'tert_butyl':    ('[CX4]([CH3])([CH3])[CH3]', ('tert-butyl', 'tbu', 't-butyl')),
    'cyclopropyl':   ('[CH1]1[CH2][CH2]1',        ('cyclopropyl',)),
    'phenyl':        ('c1ccccc1',                 ('phenyl', 'benzene', 'aryl ring')),
    'pyridine':      ('n1ccccc1',                 ('pyridine', 'pyridyl')),
    'piperazine':    ('C1CNCCN1',                 ('piperazine',)),
    'morpholine':    ('C1COCCN1',                 ('morpholine',)),
    'piperidine':    ('C1CCNCC1',                 ('piperidine',)),
    'acrylamide':    ('C=CC(=O)N',                ('acrylamide', 'acryl', 'michael acceptor')),
}
COMPILED = {k: (Chem.MolFromSmarts(v[0]), v[1]) for k, v in GROUPS.items()}


def counts(smi):
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return None
    return {k: len(m.GetSubstructMatches(pat)) for k, (pat, _) in COMPILED.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rows')
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.rows) if l.strip()]

    n_scored = n_edit = n_leak = 0
    no_edit = 0
    per_group = collections.Counter()
    leak_group = collections.Counter()
    for r in rows:
        ci, ca = counts(r.get('input_smiles')), counts(r.get('analogue_smiles'))
        sent = (r.get('sentence') or '').lower()
        if ci is None or ca is None or not sent:
            continue
        n_scored += 1
        added = [k for k in COMPILED if ca[k] > ci[k]]      # direction-aware: additions only
        if not added:
            no_edit += 1
            continue
        n_edit += 1
        for g in added:
            per_group[g] += 1
        named = [g for g in added if any(w in sent for w in COMPILED[g][1])]
        if named:
            n_leak += 1
            for g in named:
                leak_group[g] += 1

    print('rows scored            %d' % n_scored)
    print('  no group ADDED (edit is a removal/swap this vocabulary cannot see)  %d (%.1f%%)'
          % (no_edit, 100.0 * no_edit / max(1, n_scored)))
    print('  edit adds >=1 known group                                           %d' % n_edit)
    print()
    print('UPPER bound on transcription: rationale names a group the edit added')
    print('   %d / %d = %.1f%%' % (n_leak, n_edit, 100.0 * n_leak / max(1, n_edit)))
    print('LOWER bound on genuine specificity: edit named nowhere in the rationale')
    print('   %d / %d = %.1f%%' % (n_edit - n_leak, n_edit, 100.0 * (n_edit - n_leak) / max(1, n_edit)))
    print()
    print('%-16s %7s %7s %7s' % ('added group', 'rows', 'named', 'named%'))
    for g, c in per_group.most_common(14):
        print('%-16s %7d %7d %6.1f%%' % (g, c, leak_group[g], 100.0 * leak_group[g] / c))


if __name__ == '__main__':
    main()
