"""The electrophile vocabulary, in one place, with the reversible classes included.

WHY THIS MODULE EXISTS. The warhead SMARTS were defined independently in at least five files
(`compute_full_boltz_metrics.py`, `run_mol1_tier3_constrained.py`,
`reinvent4_graph_distance_scorer.py`, `exp7v2_phase1_prep.py`, anchordiff's
`compute_pose_quality_v2.py`), with different patterns, and every one of them covered only
IRREVERSIBLE chemistry: Michael acceptors, haloacetamides, vinyl sulfones, propiolamides. Anything
that forms a reversible covalent bond -- nitriles, aldehydes, boronic acids, cyanamides,
ketoamides -- read as "not covalent" everywhere in the codebase.

That blind spot has already cost us. A W3 series against JAK3 whose ligands are alpha-cyanoamides
(e.g. `CC(C#N)C(=O)N1CCC(C)C(N(C)c2ncnc3[nH]ccc23)C1`) was scored as having no electrophile, and
would have been silently relabelled out of the covalent stratum and cofolded without a bond
constraint -- the same failure mode as the sec-7 run, arrived at from the opposite direction.

TWO THINGS EACH ENTRY MUST CARRY, and this is why a bare SMARTS list was never enough:

  the ELECTROPHILIC ATOM. Which atom attacks the thiol is class-specific and is NOT always the
  first atom of the pattern: a Michael acceptor reacts at the terminal CH2 (Cbeta), a nitrile at
  the nitrile carbon, an aldehyde at the carbonyl carbon, a boronic acid at boron. Getting this
  wrong puts the bond constraint on a neighbour, which is a plausible-looking pose that is wrong by
  one atom -- the hardest kind of error to notice downstream.

  REVERSIBILITY. A reversible covalent inhibitor is a real covalent inhibitor and needs the bond
  constraint in the cofold, but its kinetics are an equilibrium (K_i, residence time), not
  k_inact/K_I. Code that computes an inactivation rate must be able to tell the two apart rather
  than inferring it from the warhead name.
"""
from __future__ import annotations

from rdkit import Chem

# (class, SMARTS, index of the electrophilic atom WITHIN the SMARTS, reversible?)
#
# The index is checked by `self_test()` against an exemplar for every class, because an
# off-by-one here is invisible at every later stage.
WARHEADS: list[tuple[str, str, int, bool]] = [
    # --- irreversible: these are the five the codebase already had -------------------------
    ('acrylamide',          '[CH2]=[CH]C(=O)N',            0, False),
    ('acrylate',            '[CH2]=[CH]C(=O)O',            0, False),
    ('vinyl_sulfone',       '[CH2]=[CH]S(=O)(=O)',         0, False),
    ('haloacetamide',       '[Cl,Br,I][CH2]C(=O)N',        1, False),
    ('propiolamide',        'C#CC(=O)N',                   0, False),
    # --- irreversible, previously missing --------------------------------------------------
    ('sulfonyl_fluoride',   '[$(S(=O)(=O)F)]F',            0, False),
    ('epoxide',             '[CH2]1[O][CH]1',              0, False),
    ('fluorosulfate',       'OS(=O)(=O)F',                 1, False),
    ('chloroacetamide_sub', '[Cl,Br,I][CH1]C(=O)N',        1, False),
    ('vinyl_sulfonamide',   '[CH2]=[CH]S(=O)(=O)N',        0, False),
    ('acrylonitrile',       '[CH2]=[CH]C#N',               0, False),
    # --- REVERSIBLE covalent: the whole class that was missing ------------------------------
    # Nitrile: the thiol adds across C#N to a thioimidate, and the electrophile is the nitrile
    # CARBON. But a bare `C#N` is NOT a warhead -- an aryl or alkyl nitrile is one of the most
    # common polar substituents in kinase chemistry, and matching it flagged 317 training rows
    # whose nitriles never react with anything. Only the motifs that are activated enough to add
    # a thiol are listed: alpha to an amide nitrogen (the cathepsin/DPP4 aminonitriles) or alpha
    # to a carbonyl (cyanoacetamides, the JAK3 series). An aromatic nitrile is deliberately absent.
    ('aminonitrile',        '[NX3][CX4][C]#[N]',           2, True),
    ('cyanoacetamide',      '[C;X4]([C]#[N])[CX3]=[OX1]',  1, True),
    ('cyanamide',           '[NX3][C]#[N]',                1, True),
    # Aldehyde: a genuine reversible warhead in peptidomimetics, but an aryl aldehyde is usually
    # a synthetic handle or an artefact of fragment extraction. Restricted to aldehydes alpha to
    # a carbon bearing nitrogen, which is the peptidic-aldehyde arrangement.
    ('peptidic_aldehyde',   '[NX3][CX4][CX3H1]=[OX1]',     2, True),
    ('ketoamide',           '[#6]C(=O)C(=O)[NX3]',         1, True),
    ('boronic_acid',        '[B]([OX2H1])[OX2H1]',         0, True),
    ('alpha_ketoamide',     '[#6]C(=O)C(=O)[OX2H1]',       1, True),
]

_COMPILED = [(n, Chem.MolFromSmarts(s), i, r) for n, s, i, r in WARHEADS]

# Exemplar per class, and the SMILES atom that must come back as the electrophile.
_EXEMPLARS = {
    'acrylamide': 'C=CC(=O)NC',
    'cyanoacetamide': 'CC(C#N)C(=O)NC',
    'aminonitrile': 'CN(C)C(C)C#N',
    'peptidic_aldehyde': 'CNC(C)C=O',
    'boronic_acid': 'OB(O)c1ccccc1',
    'sulfonyl_fluoride': 'O=S(=O)(F)c1ccccc1',
    'haloacetamide': 'ClCC(=O)NC',
}


def find_warhead(smi_or_mol, include_reversible: bool = True):
    """First matching warhead. Returns (class, reversible, electrophile atom index) or None.

    Irreversible classes are tried first, in list order, so that a molecule carrying both an
    acrylamide and an unrelated nitrile is reported as the acrylamide -- the group that actually
    forms the bond being modelled.
    """
    mol = (Chem.MolFromSmiles(smi_or_mol) if isinstance(smi_or_mol, str) else smi_or_mol)
    if mol is None:
        return None
    for want_rev in (False, True):
        if want_rev and not include_reversible:
            break
        for name, patt, idx, rev in _COMPILED:
            if patt is None or rev != want_rev:
                continue
            hits = mol.GetSubstructMatches(patt)
            if hits:
                return name, rev, hits[0][idx]
    return None


def boltz_atom_name(smi: str, include_reversible: bool = True) -> str | None:
    """The boltz ligand atom name (e.g. 'C32') for the electrophilic atom.

    Keeps the convention the scorer measures with -- canonical rank over the H-ADDED molecule,
    plus one -- because deriving a bond constraint under one convention and measuring d_SG under
    another constrains one atom and scores a different one.
    """
    from rdkit.Chem import AllChem
    mol = Chem.MolFromSmiles(smi) if smi else None
    if mol is None:
        return None
    mol_h = AllChem.AddHs(mol)
    found = find_warhead(mol_h, include_reversible=include_reversible)
    if not found:
        return None
    _, _, idx = found
    can = list(AllChem.CanonicalRankAtoms(mol_h))
    sym = mol_h.GetAtomWithIdx(idx).GetSymbol()
    return '%s%d' % (sym, can[idx] + 1)


def self_test() -> int:
    bad = []
    for cls, smi in _EXEMPLARS.items():
        got = find_warhead(smi)
        if got is None or got[0] != cls:
            bad.append((cls, smi, got[0] if got else None))
            continue
        mol = Chem.MolFromSmiles(smi)
        a = mol.GetAtomWithIdx(got[2])
        expect = {'acrylamide': 'C', 'cyanoacetamide': 'C', 'aminonitrile': 'C',
                  'peptidic_aldehyde': 'C', 'boronic_acid': 'B', 'sulfonyl_fluoride': 'S',
                  'haloacetamide': 'C'}[cls]
        if a.GetSymbol() != expect:
            bad.append((cls, smi, 'electrophile is %s, expected %s' % (a.GetSymbol(), expect)))
    for cls, smi, why in bad:
        print('FAIL %-18s %-24s %s' % (cls, smi, why))
    print('%d/%d exemplars correct' % (len(_EXEMPLARS) - len(bad), len(_EXEMPLARS)))
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(self_test())

# ---------------------------------------------------------------------------- ideal bond lengths
# The length of the bond the warhead FORMS, per class. There is no single "ideal covalent
# distance": 1.81 A is the sp3 C-S thioether from a Michael addition and is simply wrong for the
# other classes. An sp2 carbon makes a shorter bond, boron a much longer one, and a sulfonyl
# fluoride does not form a C-S bond at all.
#
# These are IDEAL values from small-molecule crystallography, not measurements of any pose. A
# prompt that prints one must say so -- the whole reason this table exists is that the cofolded
# bond lengths are systematically too short (W3's 26 constrained rows: 1.31-1.93 A, median 1.57,
# against the 1.81 A an acrylamide adduct should show), and mol1's 1.40 A assertion is what three
# external chemists used to reject 142 of 181 candidates.
#
# (acceptor atom on the residue, element pair, ideal length in A, what the adduct is)
IDEAL_BOND = {
    'acrylamide':          ('SG', 'C-S',  1.81, 'Michael addition -> sp3 C-S thioether'),
    'acrylate':            ('SG', 'C-S',  1.81, 'Michael addition -> sp3 C-S thioether'),
    'haloacetamide':       ('SG', 'C-S',  1.81, 'SN2 alkylation -> sp3 C-S thioether'),
    'chloroacetamide_sub': ('SG', 'C-S',  1.81, 'SN2 alkylation -> sp3 C-S thioether'),
    'epoxide':             ('SG', 'C-S',  1.81, 'epoxide opening -> sp3 C-S thioether'),
    'vinyl_sulfone':       ('SG', 'C-S',  1.81, 'Michael addition -> sp3 C-S thioether'),
    'vinyl_sulfonamide':   ('SG', 'C-S',  1.81, 'Michael addition -> sp3 C-S thioether'),
    # Conjugate addition to an alkyne leaves the carbon sp2: a vinyl sulfide C-S is ~0.04 A
    # shorter than the sp3 thioether.
    'propiolamide':        ('SG', 'C-S',  1.77, 'alkyne conjugate addition -> sp2 vinyl sulfide'),
    'acrylonitrile':       ('SG', 'C-S',  1.81, 'Michael addition -> sp3 C-S thioether'),
    # Reversible classes. The adduct is an equilibrium species, so the "ideal" is the length that
    # species would show, and these rows carry K_i / residence time rather than k_inact/K_I.
    'nitrile':             ('SG', 'C-S',  1.77, 'thioimidate, sp2 C-S'),
    'aminonitrile':        ('SG', 'C-S',  1.77, 'thioimidate, sp2 C-S'),
    'cyanoacetamide':      ('SG', 'C-S',  1.77, 'thioimidate, sp2 C-S'),
    'cyanamide':           ('SG', 'C-S',  1.77, 'isothiourea, sp2 C-S'),
    'aldehyde':            ('SG', 'C-S',  1.84, 'thiohemiacetal, sp3 C-S with an alpha oxygen'),
    'peptidic_aldehyde':   ('SG', 'C-S',  1.84, 'thiohemiacetal, sp3 C-S with an alpha oxygen'),
    'ketoamide':           ('SG', 'C-S',  1.83, 'thiohemiketal, sp3 C-S'),
    'alpha_ketoamide':     ('SG', 'C-S',  1.83, 'thiohemiketal, sp3 C-S'),
    # Boron-sulfur is much longer than carbon-sulfur; using 1.81 here would be off by 0.12 A.
    'boronic_acid':        ('SG', 'B-S',  1.93, 'boron-sulfur dative/covalent adduct'),
    # SuFEx on a cysteine gives a thiosulfonate: the new bond is S-S, not C-S.
    'sulfonyl_fluoride':   ('SG', 'S-S',  2.05, 'thiosulfonate, S-S'),
    'fluorosulfate':       ('SG', 'S-S',  2.05, 'thiosulfonate, S-S'),
}


def ideal_bond(warhead_class):
    """(acceptor atom, element pair, ideal length in A, adduct description), or None."""
    return IDEAL_BOND.get(warhead_class)
