#!/usr/bin/env python
"""Covalent warhead x nucleophile reaction rules for LLM ladder rung 1.

WHAT RUNG 1 IS. The plan asks for ~1e6 pre->post covalent reaction examples. The ChEMBL count
(stage0 rung1_count) found 154,249 warhead-bearing molecules / 158,889 warhead matches -- 6.3x
short of 1e6 on its own. The route to the target is the NUCLEOPHILE axis: one electrophile
reacting with Cys vs Ser vs Lys gives genuinely different adducts, and nucleophile identity is
already a field in the 63-d reaction state the CovRXN encoder consumes. So rung 1 is ~159k
distinct electrophiles seen under several partners, NOT 1e6 distinct molecules, and it must be
stamped that way rather than quoted as "1e6 examples".

WHY THE PRODUCT IS COMPUTED, NOT LABELLED. Each adduct is the output of a deterministic RDKit
transform encoding the mechanism the warhead actually undergoes. Nothing here is a heuristic
annotation that could turn out to be a relabelling of its own input -- the failure that killed
the INTENT axis in the CDL grammar.

NUCLEOPHILES are methyl-capped side-chain mimics, so the adduct is a small molecule rather than
a peptide fragment: Cys CS, Ser CO, Thr CC(C)O, Tyr c1ccc(O)cc1, Lys CCCCN, His imidazole.

EVERY RULE IS VERIFIED against a hand-checked substrate before any corpus is written.
"""
from __future__ import annotations
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog('rdApp.*')

# side-chain mimic -> (SMILES, the attacking atom's SMARTS)
NUC = {
    'CYS': ('CS',            '[SX2H1]'),
    'SER': ('CO',            '[OX2H1]'),
    'THR': ('CC(C)O',        '[OX2H1]'),
    'TYR': ('Oc1ccccc1',     '[OX2H1]'),
    'LYS': ('CCCCN',         '[NX3H2]'),
    'HIS': ('c1c[nH]cn1',    '[nX3H1]'),
}

# warhead -> (reaction SMARTS with the nucleophile as reactant 2, which nucleophiles apply)
RULES = {
    # Michael acceptors: Nu adds to the TERMINAL carbon, alpha carbon gets H.
    'acrylamide':      ('[CX3;H2:1]=[CX3;H1:2][CX3:3](=[OX1:4])[NX3:5].{NU6}>>'
                        '[CH2:1]([*:6])[CH2:2][C:3](=[O:4])[N:5]',
                        ('CYS', 'SER', 'LYS', 'HIS', 'THR', 'TYR')),
    'vinyl_sulfone':   ('[CX3;H2:1]=[CX3;H1:2][SX4:3](=[OX1:4])=[OX1:5].{NU6}>>'
                        '[CH2:1]([*:6])[CH2:2][S:3](=[O:4])=[O:5]',
                        ('CYS', 'SER', 'LYS')),
    'acrylate':        ('[CX3;H2:1]=[CX3;H1:2][CX3:3](=[OX1:4])[OX2:5].{NU6}>>'
                        '[CH2:1]([*:6])[CH2:2][C:3](=[O:4])[O:5]',
                        ('CYS', 'SER', 'LYS')),
    'propiolamide':    ('[CX2;H1:1]#[CX2:2][CX3:3](=[OX1:4])[NX3:5].{NU6}>>'
                        '[CH1:1]([*:6])=[CH1:2][C:3](=[O:4])[N:5]',
                        ('CYS', 'LYS')),
    # SN2 displacements: the leaving group goes, Nu takes its place.
    'chloroacetamide': ('[Cl][CX4;H2:1][CX3:2](=[OX1:3])[NX3:4].{NU5}>>'
                        '[CH2:1]([*:5])[C:2](=[O:3])[N:4]',
                        ('CYS', 'SER', 'LYS', 'HIS')),
    'sulfonyl_F':      ('[F][SX4:1](=[OX1:2])=[OX1:3].{NU4}>>'
                        '[S:1]([*:4])(=[O:2])=[O:3]',
                        ('SER', 'TYR', 'LYS', 'HIS')),
    # Additions across a pi bond that KEEP both partners.
    'nitrile':         ('[NX1:1]#[CX2:2].{NU3}>>[N:1]=[C:2][*:3]',
                        ('CYS',)),
    'aldehyde':        ('[CX3;H1:1]=[OX1:2].{NU3}>>[C:1]([O:2])[*:3]',
                        ('CYS', 'SER', 'LYS')),
    'alpha_keto_amide': ('[CX3:1](=[OX1:2])[CX3:3](=[OX1:4])[NX3:5].{NU6}>>'
                         '[C:1]([O:2])([*:6])[C:3](=[O:4])[N:5]',
                         ('CYS', 'SER')),
    # Ring opening.
    'epoxide':         ('[CX4;R:1]1[OX2;R:2][CX4;R:3]1.{NU4}>>[C:1]([*:4])[C:3][O:2]',
                        ('CYS', 'SER', 'LYS', 'HIS')),
    # Exchange.
}

def _build(tmpl, nuc):
    """Instantiate a rule for ONE nucleophile, naming its attacking atom explicitly."""
    pat = NUC[nuc][1]
    out = tmpl
    for n in ('3', '4', '5', '6'):
        out = out.replace('{NU%s}' % n, pat[:-1] + ':' + n + ']')
    return AllChem.ReactionFromSmarts(out)


_RX = {}
for _k, (_t, _nl) in RULES.items():
    for _n in _nl:
        _r = _build(_t, _n)
        assert _r is not None, 'unparseable rule %s x %s' % (_k, _n)
        _RX[(_k, _n)] = _r


def react(warhead, smiles, nuc):
    """Apply one warhead x nucleophile rule. Returns canonical adduct SMILES, or None."""
    rx = _RX.get((warhead, nuc))
    if rx is None:
        return None
    m = Chem.MolFromSmiles(smiles)
    n = Chem.MolFromSmiles(NUC[nuc][0])
    if m is None or n is None:
        return None
    try:
        prods = rx.RunReactants((m, n))
    except Exception:
        return None
    for tup in prods:
        p = tup[0]
        try:
            Chem.SanitizeMol(p)
        except Exception:
            continue
        s = Chem.MolToSmiles(p)
        # A product that lost the nucleophile entirely, or came back as fragments, is not an
        # adduct. Require ONE connected molecule that grew relative to the electrophile.
        if not s or '.' in s or s == Chem.MolToSmiles(m):
            continue
        if p.GetNumHeavyAtoms() <= m.GetNumHeavyAtoms():
            continue
        return s
    return None


# ---- verification: hand-checked substrate per rule, product asserted non-trivial -------------
CHECKS = [
    ('acrylamide',      'C=CC(=O)Nc1ccccc1', 'CYS', 'thia-Michael adduct, sp3 C-S'),
    ('acrylamide',      'C=CC(=O)Nc1ccccc1', 'LYS', 'aza-Michael adduct'),
    ('vinyl_sulfone',   'C=CS(=O)(=O)c1ccccc1', 'CYS', 'vinyl sulfone Michael'),
    ('chloroacetamide', 'ClCC(=O)Nc1ccccc1', 'CYS', 'SN2, Cl displaced'),
    ('nitrile',         'N#Cc1ccccc1', 'CYS', 'thioimidate'),
    ('epoxide',         'C1OC1c1ccccc1', 'CYS', 'ring opened'),
    ('aldehyde',        'O=Cc1ccccc1', 'CYS', 'thiohemiacetal'),
    ('sulfonyl_F',      'O=S(=O)(F)c1ccccc1', 'TYR', 'sulfonylation, F displaced'),
    ('alpha_keto_amide', 'O=C(C(=O)NC)c1ccccc1', 'CYS', 'hemithioketal'),
    ('propiolamide',    'C#CC(=O)Nc1ccccc1', 'CYS', 'alkyne Michael -> vinyl'),
    ('acrylate',        'C=CC(=O)OC', 'CYS', 'acrylate Michael'),
]

if __name__ == '__main__':
    ok = 0
    for wh, smi, nuc, note in CHECKS:
        p = react(wh, smi, nuc)
        good = p is not None
        # the leaving group must actually be gone where one exists
        if good and wh == 'chloroacetamide':
            good = 'Cl' not in p
        if good and wh == 'sulfonyl_F':
            good = 'F' not in p
        ok += good
        print('%-18s %-4s %-28s -> %-46s %s  (%s)'
              % (wh, nuc, smi, p, 'OK' if good else 'FAIL', note))
    print('\n%d/%d rules verified' % (ok, len(CHECKS)))
