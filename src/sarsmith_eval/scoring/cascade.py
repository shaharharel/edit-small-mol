"""The decomposed C1-C4 covalent cascade (spec §5, approved 2026-12-23).

This REPLACES the seven-gate ``CHR_GATES`` composite as the primary scientific evaluation. Both
legacy implementations stay untouched in ``experiments/eval_lingo3dmol_plans.py`` and are reported
only as ``legacy_CHR`` / ``legacy_CHR_v2`` for historical reproducibility.

The approved decisions, each implemented here:

1. **Electrophile-centered attack angle.** The angle is measured AT the electrophilic carbon,
   between (C_elec -> SG) and (C_elec -> C_alpha). The SG-centered variant is excluded: its own
   docstring records that it "will pass by construction whenever CB sits at 1.85 A along the
   (SG->CB) attack vector" and that it did not catch the collinear bug. Tolerance stays +-30 deg
   provisionally, with sensitivity reported at +-15/20/30. Continuous measurements preserved.
2. **Pre-reaction geometry is separated from bonded-adduct geometry.** 1.7-3.0 A is NOT used as a
   universal criterion. A bonded adduct is scored on bond geometry; an unbonded pose is scored on
   approach geometry; the two never share a threshold or a column. Geometry imposed during
   complex construction is never rewarded -- see ``imposed_bond``.
3. **Predicates are warhead-specific.** Acrylamide is implemented. Any other chemistry is
   explicitly ``unscored`` with coverage reported, not failed, and not force-fitted.
4. **Program cards** carry the per-program configuration (anchor atom, warhead, thresholds).
5. **QED and MW are reported independently**, never inside the cascade.
6. **Regression tests** cover the angle-by-construction defect.

Every stage returns a ``StageResult`` carrying a verdict in {pass, fail, unscored} plus the
continuous measurements behind it, so nothing is reduced to a bit before it is reported.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------------
# Thresholds. Provisional until validated against reference complexes (decision 1).
# ---------------------------------------------------------------------------
BURGI_DUNITZ_TARGET_DEG = 107.0
BD_TOLERANCES_DEG = (15.0, 20.0, 30.0)      # sensitivity grid; 30 is the reported primary
BD_PRIMARY_TOL_DEG = 30.0

# Decision 2: two regimes, never one interval.
#: Bonded C-S distance windows, in angstrom. Selectable; NOT frozen.
#:
#: "legacy" is the original literature-derived interval. "candidate_2026_12_23" comes from
#: measuring 593 experimentally-determined covalent complexes (validate_c3_c4.py): the misses
#: under the legacy window fall overwhelmingly BELOW it, 47 of 359 warhead-like adducts against 5
#: above, so the lower bound rejects real chemistry nine times more often than the upper. Capture
#: on warhead-like adducts rises 85.5% -> 97.5%.
#:
#: Both are kept so sensitivity can be reported either way. An earlier recommendation to widen the
#: UPPER bound toward 2.35 A was withdrawn: that tail was heme thioethers and nucleotide linkages,
#: not warhead chemistry.
CS_BOND_WINDOWS = {
    "legacy": (1.70, 1.95),
    "candidate_2026_12_23": (1.60, 1.95),
}

#: Which window scoring uses by default. Approved 2026-12-24 as the PROVISIONAL default for
#: supported bonded C-S adducts; the legacy interval is retained above for sensitivity reporting.
#: Still provisional, NOT frozen: before any freeze, specificity must be established alongside
#: recovery on positive reference structures. Recovery alone cannot justify a wider window -- a
#: window wide enough to admit every true adduct also admits non-adducts, and only the specificity
#: arm distinguishes the two. Override per run, never by editing this.
DEFAULT_CS_WINDOW = "candidate_2026_12_23"


def cs_bond_window(name=None):
    """The (lo, hi) bonded C-S window. Unknown names raise rather than silently defaulting."""
    key = name or DEFAULT_CS_WINDOW
    if key not in CS_BOND_WINDOWS:
        raise KeyError(f"unknown C-S window {key!r}; known: {sorted(CS_BOND_WINDOWS)}")
    return CS_BOND_WINDOWS[key]


BONDED_CS_BOND_A = CS_BOND_WINDOWS[DEFAULT_CS_WINDOW]             # a formed C-S single bond
PREREACTION_APPROACH_A = (2.50, 4.50)       # poised to react, not yet bonded
IMPOSED_BOND_MAX_A = 2.10                   # at or below this, assume the bond was imposed

CONNECTIVITY_LARGEST_FRAC = 0.80            # reused from the validated legacy gate


#: Retro-Michael: a Cys-S-CH2-CH2-C(=O)N adduct back to the free CH2=CH-C(=O)N acrylamide.
#: The thiol partner (a methanethiol stand-in or a whole cysteine residue, whichever the complex
#: carries) is dropped, leaving the ligand exactly as the model proposed it. Verified not to fire
#: on a free acrylamide, so an unbonded pose is never silently "de-adducted".
ACRYLAMIDE_RETRO_MICHAEL = "[S:1][CH2:2][CH2:3][C:4](=[O:5])[NX3:6]>>[CH2:2]=[CH:3][C:4](=[O:5])[N:6]"

#: Outcomes of the pose/candidate identity check.
POSE_EXACT = "exact"                    # pose is the candidate
POSE_ADDUCT = "adduct"                  # pose is the candidate's approved covalent adduct
POSE_MISMATCH = "mismatch"              # pose is a DIFFERENT molecule: no geometric credit
POSE_UNREADABLE = "unreadable"          # the pose or the candidate would not parse


class Verdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNSCORED = "unscored"


@dataclass
class StageResult:
    stage: str
    verdict: Verdict
    reason: str = ""
    measurements: Dict[str, Optional[float]] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.verdict is Verdict.PASS


@dataclass
class ProgramCard:
    """Per-program configuration (decision 4). One reviewed card per program."""

    name: str
    warhead: str                                  # 'acrylamide' | other (-> unscored)
    warhead_smarts: str = "[CH2]=[CH]C(=O)[NX3]"
    anchor_residue: str = ""                      # e.g. 'CYS346'
    bd_target_deg: float = BURGI_DUNITZ_TARGET_DEG
    bd_primary_tol_deg: float = BD_PRIMARY_TOL_DEG
    bonded_bond_a: Tuple[float, float] = BONDED_CS_BOND_A
    prereaction_a: Tuple[float, float] = PREREACTION_APPROACH_A
    #: The ONE transformation by which a supplied pose may legitimately differ from the free
    #: candidate: the covalent adduct. For acrylamide that is thiol Michael addition, and the
    #: retro reaction below maps the adduct in the pose back to the free candidate so the two can
    #: be compared. Any OTHER difference is a mismatch. An empty string means no transformation is
    #: approved for this card, so only exact identity is accepted.
    adduct_retro_smarts: str = ACRYLAMIDE_RETRO_MICHAEL
    notes: str = ""

    @property
    def supported(self) -> bool:
        return self.warhead == "acrylamide"


# Initial cards (decision 4). ZAP70 plus the historical covalent programs.
PROGRAM_CARDS: Dict[str, ProgramCard] = {
    "ZAP70": ProgramCard(
        name="ZAP70", warhead="acrylamide", anchor_residue="CYS346",
        notes="Cys346 is canonical; anything labelled Cys560 predates the May-2026 fix.",
    ),
    "historical_covalent": ProgramCard(
        name="historical_covalent", warhead="acrylamide",
        notes="the 18 historical covalent programme inputs; 15/18 had no electrophile in the "
              "extracted input (see the covalent adduct extraction defect) -- those are unscored "
              "at C2, not failed.",
    ),
}


def _angle_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return float("nan")
    c = max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))
    return math.degrees(math.acos(c))


def _largest_fragment(mol: Chem.Mol) -> Optional[Chem.Mol]:
    """Biggest fragment by heavy atoms. Correct for SIZE questions only -- see _principal_fragment.

    Kept because C1's ``largest_fragment_fraction`` is a genuine question about how concentrated
    the heavy atoms are. It must NOT be used to decide which fragment is the molecule.
    """
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if not frags:
        return None
    return max(frags, key=lambda m: m.GetNumHeavyAtoms())


#: Fragments that come from how a compound was salted, solvated or co-crystallised rather than
#: from its chemistry. Canonical copy: covalentformer_model.writer_bridge imports it FROM HERE so
#: there is one list, not two that drift.
#:
#: THE CRITERION, settled with the data owner: a minor fragment is a counterion or solvate IFF it
#: is a species that occurs as a pharmaceutical counterion or crystallisation solvent --
#: VOCABULARY MEMBERSHIP, checkable against an external reference, never computed from the record.
#: To dispute the rule, dispute the vocabulary's external reference, not a membership decision.
#:
#: WHAT IT DOES NOT DECIDE, recorded rather than resolved by assertion. I argued the boundary is
#: salt-versus-co-former, which turns on the partner's charge state. That axis is real and this
#: vocabulary does not settle it -- but it is NOT the axis the category asks about. The category
#: separates "present because of how the compound was isolated" from "present because the
#: extraction is wrong", and formate is isolation under EITHER chemical reading. So the label
#: agrees while the chemistry stays contested, which is the honest state and is published as such.
#:
#: Charge as recorded carries no information here, measured across both matched-core panels rather
#: than assumed: of 359 minor fragments only 31 are written as ions ([I-] 24, [Na+] 4). All 190
#: hydrochlorides are written neutral ".Cl", and formate ".O=CO" by the same convention, so a
#: charge test would put HCl and formate in one class and call both neutral.
FORMULATION_FRAGMENTS = frozenset("""
Cl Br I F [Cl-] [Br-] [I-] [F-] [Na+] [K+] [Li+] [NH4+] [OH-] O
[O-]S(=O)(=O)O OS(=O)(=O)O CS(=O)(=O)O [O-]S(=O)(=O)C
OC(=O)C(F)(F)F O=C(O)C(F)(F)F OC(=O)C O=C(O)C CC(=O)O
O=CO OC=O C(=O)O
OC(=O)C(O)C(O)C(=O)O O=C(O)C(O)C(O)C(=O)O
OC(=O)C(=O)O O=C(O)C(=O)O
OC(=O)/C=C\\C(=O)O OC(=O)CC(O)(CC(=O)O)C(=O)O
[Ca+2] [Mg+2] [Zn+2] [Ca++] [Mg++]
Cc1ccc(S(=O)(=O)O)cc1 NS(=O)(=O)O O=S(O)O CCOC(C)=O O=C(O)/C=C/C(=O)O
""".split())


def _normalised_key(frag: Chem.Mol):
    """One species, one key: neutralise the charge, drop the stereo, then canonicalise.

    THE VOCABULARY WAS KEYED ON A REPRESENTATION, NOT ON A SPECIES, and that cost two rounds.
    Tartaric acid was held flat while the corpus writes stereocentres, so the entry never matched
    and tartrate fell through to size. Fixing stereo left the identical trap one axis over:
    `Cc1ccc(S(=O)(=O)[O-])cc1` is not `Cc1ccc(S(=O)(=O)O)cc1`, so a tosylate written as the ANION
    missed and picked the counterion. The data owner had already measured the exposure without
    anyone connecting it -- 305 of 336 minor fragments are written neutral, so 31 are written
    charged and were matched only by whichever form someone happened to type.

    Stereo was one way a species becomes two canonical strings; charge is another; there will be
    a third. So the fix is not more entries and not a third blindness flag but NORMALISING BEFORE
    LOOKUP, which puts the burden on one function instead of on the completeness of a list.

    Uncharger is deliberately conservative and that is what makes this safe: it neutralises a
    carboxylate or a sulfonate but leaves [Na+] and a quaternary ammonium charged, because those
    cannot be neutralised without changing the species. So no drug becomes a counterion by being
    normalised -- verified on the corpus, not assumed.

    MEASURED SCOPE: THIS CHANGES ZERO REAL RECORDS, like the identity fix before it. The
    coordinator reported the charge defect as live and then measured their own claim: of 139
    multi-fragment occurrences in the matched-core panels, 16 carry a formal charge and 0 have
    identity disagreeing with size. Their anion probes inverted only because they were built
    against ethoxybenzene, a deliberately tiny drug chosen to expose ordering. So this is a
    property pin on an armed trap, not a repair of a reported number -- the same standing as
    _principal_fragment and explicitly NOT the standing of the C1 parent-fragment fix, which moved
    6 misclassified attempts on shipped numbers.
    """
    try:
        neutral = _UNCHARGER.uncharge(Chem.Mol(frag))
        return Chem.MolToSmiles(neutral, isomericSmiles=False)
    except Exception:                                          # noqa: BLE001
        return None


def _is_formulation_fragment(frag: Chem.Mol) -> bool:
    """Membership is STEREO-BLIND, and that was not a refinement -- it was the live defect.

    This list already held tartaric acid as the flat "OC(=O)C(O)C(O)C(=O)O". The corpus writes it
    with stereocentres, "O=C(O)[C@H](O)[C@@H](O)C(=O)O", which canonicalises to a different
    string -- so the entry never matched, the lookup recognised NEITHER fragment of a tartrate
    salt, concluded "several substantive" and fell through to size, picking tartaric acid at 10
    heavy atoms. The exact failure the identity rule was written to remove, surviving it on the
    very molecule used to demonstrate it, because an unmatched entry fails OPEN into the fallback.

    L- and D-tartaric acid are both tartaric acid for this purpose, so the key is built without
    stereochemistry and a counterion matches however the record happens to write it.
    """
    # A FAILURE IN THE FIRST ATTEMPT MUST NOT PREEMPT THE SECOND. The except here used to
    # `return False`, so an exception in the flat canonicalisation skipped the normalised lookup
    # ENTIRELY -- the path that exists precisely to catch what the flat one misses -- and returned
    # a confident "not formulation". The baselines owner read it off the diff; I could not
    # demonstrate it firing on any probe, and fixed the structure anyway, because "I could not
    # reach it" is not "it cannot happen", and the whole lesson of this vocabulary is that a
    # lookup which falls back on a miss cannot tell you it missed.
    for attempt in (lambda: Chem.MolToSmiles(frag, isomericSmiles=False) in _FORMULATION_KEYS,
                    lambda: Chem.MolToSmiles(frag) in _FORMULATION_KEYS,
                    lambda: (_normalised_key(frag) or None) in _NORMALISED_KEYS):
        try:
            if attempt():
                return True
        except Exception:                                      # noqa: BLE001
            continue
    return False


def _canon_or_none(smi: str) -> Optional[str]:
    m = Chem.MolFromSmiles(smi, sanitize=False)
    try:
        return Chem.MolToSmiles(m) if m is not None else None
    except Exception:                                          # noqa: BLE001
        return None


def _canon_flat(smi: str):
    m = Chem.MolFromSmiles(smi, sanitize=False)
    try:
        return Chem.MolToSmiles(m, isomericSmiles=False) if m is not None else None
    except Exception:                                          # noqa: BLE001
        return None


#: Canonicalised once, with AND without stereochemistry, so membership depends neither on how the
#: list above was typed nor on how a record writes the species. See _is_formulation_fragment.
_FORMULATION_KEYS = frozenset(
    k for k in ([_canon_or_none(s) for s in FORMULATION_FRAGMENTS]
                + [_canon_flat(s) for s in FORMULATION_FRAGMENTS]) if k)

_UNCHARGER = rdMolStandardize.Uncharger()


def _normalised_entry_key(smi: str):
    m = Chem.MolFromSmiles(smi)
    return _normalised_key(m) if m is not None else None


#: The same normalisation applied to the vocabulary itself, so one species has one key whatever
#: protonation state or stereochemistry either side happens to be written in.
_NORMALISED_KEYS = frozenset(
    k for k in (_normalised_entry_key(s) for s in FORMULATION_FRAGMENTS) if k)


def _principal_fragment(mol: Chem.Mol):
    """WHICH FRAGMENT IS THE MOLECULE -- decided by identity, never by size.

    Size was never the property that makes something a counterion, and this exact function was
    wrong three ways for three different size proxies:

      * tartaric acid is 10 heavy atoms against ethoxybenzene's 9, so a genuine tartrate salt had
        its DRUG reported as the minor fragment and C2 failed it for "warhead present only on a
        minor fragment";
      * doc_46215's parent is a RACEMATE written as two enantiomer fragments, equal in size, so
        max() broke the tie by position and C2 ran on an arbitrary enantiomer;
      * (in the model package, string length ranked [I-] above CCN).

    Returns ``(fragment, basis)``. ``basis`` is reported rather than hidden, because when two or
    more substantive fragments are present the choice IS arbitrary and a reader must see that
    rather than receive a confident answer.

    MEASURED SCOPE, so nobody reads more into this than it earned: across all 287 multi-fragment
    records in the matched-core panels, identity and size pick the SAME fragment in every case --
    the fix changes zero real records today, and 4 still fall through to size (racemates, which
    size also gets right). The corpus has no instance where a counterion outweighs its drug; the
    data owner measured 0 of 148 on their side independently. So this is a LATENT defect fixed,
    not live breakage repaired. The trap was armed and real, and the instance count is zero.

    The C1 parent-fragment fix above is the opposite case and should not be conflated with it: 6
    misclassified attempts measured on the shipped DrugAssist baseline, with a 26% self-echo rate
    on the dihydrochloride query. One of these two fixes corrected reported numbers; this one did
    not.
    """
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if not frags:
        return None, "none"
    if len(frags) == 1:
        return frags[0], "sole_fragment"
    substantive = [f for f in frags if not _is_formulation_fragment(f)]
    if len(substantive) == 1:
        return substantive[0], "sole_substantive_fragment"
    # Two or more substantive fragments: a multi-component record. Falling back to size would
    # reproduce exactly the tie-break this function exists to remove, so the basis says so.
    pool = substantive or list(frags)
    return (max(pool, key=lambda m: m.GetNumHeavyAtoms()),
            "largest_of_several_substantive" if substantive else "largest_all_formulation")


def _flat_key(mol: Optional[Chem.Mol]) -> Optional[str]:
    """Constitutional (stereo-free) canonical SMILES: the graph, with no 3D-perceived stereo."""
    if mol is None:
        return None
    try:
        m = Chem.RemoveHs(Chem.Mol(mol))
    except Exception:
        m = Chem.Mol(mol)
    try:
        Chem.RemoveStereochemistry(m)
        return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
    except Exception:
        return None


def _iso_key(mol: Optional[Chem.Mol]) -> Optional[str]:
    if mol is None:
        return None
    try:
        return Chem.MolToSmiles(Chem.RemoveHs(Chem.Mol(mol)), isomericSmiles=True, canonical=True)
    except Exception:
        return None


def _specifies_stereo(mol: Chem.Mol) -> bool:
    """Does the candidate itself ASSERT any stereochemistry?

    If it does not, a pose that perceives stereo from its coordinates is not contradicting it and
    must not be called a mismatch -- the candidate simply did not say. If it does, a pose with
    different stereo is a different molecule.
    """
    if any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms()):
        return True
    return any(b.GetStereo() != Chem.BondStereo.STEREONONE for b in mol.GetBonds())


def _retro_adduct_keys(mol3d: Chem.Mol, smarts: str) -> set:
    """Constitutional keys of the free ligands obtained by undoing the approved adduct."""
    if not smarts:
        return set()
    try:
        rxn = AllChem.ReactionFromSmarts(smarts)
    except Exception:
        return set()
    if rxn is None:
        return set()
    try:
        flat = Chem.MolFromSmiles(_flat_key(mol3d) or "")
    except Exception:
        flat = None
    if flat is None:
        return set()
    out = set()
    try:
        for products in rxn.RunReactants((flat,)):
            for prod in products:
                try:
                    Chem.SanitizeMol(prod)
                except Exception:
                    continue
                k = _flat_key(prod)
                if k:
                    out.add(k)
    except Exception:
        return set()
    return out


def check_pose_identity(mol3d: Optional[Chem.Mol], smiles: str,
                        card: ProgramCard) -> Tuple[str, str]:
    """Is the supplied pose the molecule the candidate claims to be? (status, reason)

    WHY THIS GATE EXISTS. C3 and C4 are measured on the POSE and credited to the CANDIDATE, and
    nothing connected the two. A pose archive keyed by a stale or shifted identifier would hand
    every candidate a neighbour's geometry, and the cascade would score it without complaint: swap
    one halogen in the candidate SMILES and the fluorine pose still earned productive-geometry
    credit for the bromine. Geometry is only evidence about a candidate if it is that candidate's
    geometry.

    A covalent adduct legitimately differs from the free candidate, so the card's ONE approved
    transformation (thiol Michael addition for acrylamide) is undone before comparing, and
    nothing else is. A pose that is neither the candidate nor its approved adduct is a MISMATCH.

    Stereochemistry is handled asymmetrically and deliberately. A 3D pose always perceives stereo
    from its coordinates; a candidate SMILES often does not state any. Where the candidate asserts
    no stereocentre, a perceived one is not a contradiction. Where the candidate DOES assert one, a
    pose that disagrees is a different molecule and is refused.
    """
    if mol3d is None:
        return POSE_EXACT, "no pose to verify"
    cand = Chem.MolFromSmiles(smiles) if smiles else None
    if cand is None:
        return POSE_UNREADABLE, "the candidate SMILES does not parse"
    cand_flat, pose_flat = _flat_key(cand), _flat_key(mol3d)
    if cand_flat is None or pose_flat is None:
        return POSE_UNREADABLE, "a structure could not be canonicalised for comparison"
    if cand_flat == pose_flat:
        if _specifies_stereo(cand):
            ci, pi = _iso_key(cand), _iso_key(mol3d)
            if ci is not None and pi is not None and ci != pi:
                return POSE_MISMATCH, (
                    f"the candidate asserts stereochemistry ({ci}) that the pose contradicts "
                    f"({pi}); they are different molecules")
        return POSE_EXACT, "pose is the candidate"
    if cand_flat in _retro_adduct_keys(mol3d, card.adduct_retro_smarts):
        return POSE_ADDUCT, ("pose is the candidate's approved covalent adduct (undone by the "
                             "card's retro transformation)")
    return POSE_MISMATCH, (
        f"the pose is {pose_flat}, the candidate is {cand_flat}, and the difference is not the "
        f"card's approved adduct transformation. Geometry measured on another molecule is not "
        f"evidence about this one.")


# ---------------------------------------------------------------------------
# C1 valid ligand
# ---------------------------------------------------------------------------
def c1_valid_ligand(smiles: str, parent_smiles: Optional[str] = None) -> StageResult:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None or mol.GetNumAtoms() == 0:
        return StageResult("C1", Verdict.FAIL, "unparseable or empty")
    frags = Chem.GetMolFrags(mol)
    largest = _largest_fragment(mol)
    frac = (largest.GetNumHeavyAtoms() / mol.GetNumHeavyAtoms()) if mol.GetNumHeavyAtoms() else 0.0
    meas = {"n_fragments": float(len(frags)), "largest_fragment_fraction": frac,
            "heavy_atoms": float(mol.GetNumHeavyAtoms())}
    if frac < CONNECTIVITY_LARGEST_FRAC:
        return StageResult("C1", Verdict.FAIL,
                           f"largest fragment is {frac:.0%} of heavy atoms", meas)
    if parent_smiles:
        # THE PARENT IS ANY OF ITS FRAGMENTS, not only the whole string.
        #
        # This compared the whole parent only, so on a salt parent a model echoing the BODY scored
        # as a valid NOVEL ligand. Measured on the shipped DrugAssist stream: the dihydrochloride
        # query returned its own input 9 times in 35 parsed attempts, and a third of those were
        # counted as novel. Echoing any piece of the input is echoing the input.
        #
        # Nothing is desalted: the parent is passed through untouched. This only widens what
        # counts as the input coming back.
        out_key = Chem.MolToSmiles(mol)
        p = Chem.MolFromSmiles(parent_smiles)
        if p is not None:
            parent_forms = {Chem.MolToSmiles(p): "whole"}
            for f in Chem.GetMolFrags(p, asMols=True, sanitizeFrags=False):
                parent_forms.setdefault(Chem.MolToSmiles(f), "parent_fragment")
            form = parent_forms.get(out_key)
            if form:
                return StageResult("C1", Verdict.FAIL,
                                   "output is the parent" if form == "whole"
                                   else "output is a fragment of the parent", meas)
    return StageResult("C1", Verdict.PASS, "", meas)


# ---------------------------------------------------------------------------
# C2 required warhead retained
# ---------------------------------------------------------------------------
def c2_warhead_retained(smiles: str, card: ProgramCard) -> StageResult:
    if not card.supported:
        return StageResult("C2", Verdict.UNSCORED,
                           f"warhead chemistry '{card.warhead}' not implemented")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return StageResult("C2", Verdict.FAIL, "unparseable")
    patt = Chem.MolFromSmarts(card.warhead_smarts)
    # Which fragment is the MOLECULE, by identity. The bias toward one fragment is deliberate and
    # stays -- a warhead on a counterion must not count, and the standing caveat is to report the
    # principal-fragment percentage and never an anywhere-SMARTS. Only the CHOICE changes: a
    # tartrate salt previously had tartaric acid chosen over the drug, so a molecule carrying its
    # warhead correctly was failed for "warhead present only on a minor fragment".
    principal, basis = _principal_fragment(mol)
    n_any = len(mol.GetSubstructMatches(patt)) if patt else 0
    n_principal = len(principal.GetSubstructMatches(patt)) if (patt and principal) else 0
    meas = {"warhead_matches_anywhere": float(n_any),
            "warhead_matches_on_largest": float(n_principal),
            "warhead_matches_on_principal_fragment": float(n_principal),
            "principal_fragment_is_arbitrary": float(basis.startswith("largest_"))}
    if n_principal == 0:
        why = ("warhead present only on a minor fragment" if n_any
               else "no programme warhead present")
        if basis.startswith("largest_"):
            why += (f" (which fragment is the molecule was decided by SIZE, basis={basis}: this "
                    "record has two or more substantive fragments, so the choice is arbitrary)")
        return StageResult("C2", Verdict.FAIL, why, meas)
    return StageResult("C2", Verdict.PASS, "", meas)


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------
def _electrophile_and_alpha(mol3d: Chem.Mol, card: ProgramCard
                            ) -> Optional[Tuple[int, int]]:
    """(C_beta electrophile index, C_alpha index) for an acrylamide warhead."""
    patt = Chem.MolFromSmarts(card.warhead_smarts)
    if patt is None:
        return None
    m = mol3d.GetSubstructMatches(patt)
    if not m:
        return None
    return m[0][0], m[0][1]          # SMARTS atom 0 = [CH2]= (beta), atom 1 = [CH] (alpha)


def classify_bond_regime(d_elec_sg: float, card: ProgramCard,
                         bond_declared: Optional[bool] = None) -> str:
    """'bonded' | 'prereaction' | 'ambiguous' (decision 2).

    ``bond_declared`` is whether the complex file itself declares a covalent link. When a bond
    was declared, the pose carries geometry that was *constructed*, not predicted.
    """
    if bond_declared:
        return "bonded"
    lo, hi = card.bonded_bond_a
    if d_elec_sg <= IMPOSED_BOND_MAX_A:
        return "bonded"
    if card.prereaction_a[0] <= d_elec_sg <= card.prereaction_a[1]:
        return "prereaction"
    return "ambiguous"


# ---------------------------------------------------------------------------
# C3 appropriate warhead geometry
# ---------------------------------------------------------------------------
def c3_warhead_geometry(
    mol3d: Optional[Chem.Mol],
    sg_pos: Optional[np.ndarray],
    card: ProgramCard,
    bond_declared: Optional[bool] = None,
) -> StageResult:
    """Distance and body-atom checks. No pose -> unscored, never failed."""
    if not card.supported:
        return StageResult("C3", Verdict.UNSCORED, "warhead chemistry not implemented")
    if mol3d is None or mol3d.GetNumConformers() == 0:
        return StageResult("C3", Verdict.UNSCORED, "no pose")
    if sg_pos is None:
        return StageResult("C3", Verdict.UNSCORED, "no anchor coordinate")
    idx = _electrophile_and_alpha(mol3d, card)
    if idx is None:
        return StageResult("C3", Verdict.UNSCORED, "electrophilic carbon not locatable")
    conf = mol3d.GetConformer(0)
    p = conf.GetAtomPosition(idx[0])
    cb = np.array([p.x, p.y, p.z])
    d = float(np.linalg.norm(cb - np.asarray(sg_pos, dtype=float)))
    regime = classify_bond_regime(d, card, bond_declared)
    meas = {"d_elec_sg_A": d, "regime_bonded": 1.0 if regime == "bonded" else 0.0}

    if regime == "bonded":
        lo, hi = card.bonded_bond_a
        ok = lo <= d <= hi
        return StageResult(
            "C3", Verdict.PASS if ok else Verdict.FAIL,
            f"bonded adduct, C-S {d:.2f} A ({'in' if ok else 'outside'} {lo}-{hi})", meas)
    if regime == "prereaction":
        lo, hi = card.prereaction_a
        ok = lo <= d <= hi
        return StageResult(
            "C3", Verdict.PASS if ok else Verdict.FAIL,
            f"pre-reaction approach {d:.2f} A ({'in' if ok else 'outside'} {lo}-{hi})", meas)
    return StageResult("C3", Verdict.FAIL,
                       f"d={d:.2f} A is neither a bond nor a plausible approach", meas)


# ---------------------------------------------------------------------------
# C4 productive placement
# ---------------------------------------------------------------------------
def c4_productive_placement(
    mol3d: Optional[Chem.Mol],
    sg_pos: Optional[np.ndarray],
    card: ProgramCard,
    bond_declared: Optional[bool] = None,
) -> StageResult:
    """Electrophile-centered Burgi-Dunitz angle (decision 1).

    Scored only on the PRE-REACTION track. Where the bond was imposed during construction the
    approach angle is not evidence about the model, so the stage is unscored with
    ``imposed_bond`` recorded -- never a pass (decision 2, "never reward a geometry imposed
    during complex construction").
    """
    if not card.supported:
        return StageResult("C4", Verdict.UNSCORED, "warhead chemistry not implemented")
    if mol3d is None or mol3d.GetNumConformers() == 0:
        return StageResult("C4", Verdict.UNSCORED, "no pose")
    if sg_pos is None:
        return StageResult("C4", Verdict.UNSCORED, "no anchor coordinate")
    idx = _electrophile_and_alpha(mol3d, card)
    if idx is None:
        return StageResult("C4", Verdict.UNSCORED, "electrophilic carbon not locatable")

    conf = mol3d.GetConformer(0)
    p0 = conf.GetAtomPosition(idx[0])
    p1 = conf.GetAtomPosition(idx[1])
    a0 = np.array([p0.x, p0.y, p0.z])
    a1 = np.array([p1.x, p1.y, p1.z])
    sg = np.asarray(sg_pos, dtype=float)

    d = float(np.linalg.norm(a0 - sg))
    # measured AT the electrophilic carbon: (C_elec -> SG) vs (C_elec -> C_alpha)
    ang = _angle_deg(sg - a0, a1 - a0)
    meas: Dict[str, Optional[float]] = {
        "bd_angle_at_electrophile_deg": ang,
        "d_elec_sg_A": d,
        "bd_deviation_deg": abs(ang - card.bd_target_deg) if not math.isnan(ang) else None,
    }
    # sensitivity grid, reported alongside the primary verdict
    for tol in BD_TOLERANCES_DEG:
        meas[f"bd_within_{int(tol)}deg"] = (
            None if math.isnan(ang) else float(abs(ang - card.bd_target_deg) <= tol)
        )

    regime = classify_bond_regime(d, card, bond_declared)
    if regime == "bonded":
        meas["imposed_bond"] = 1.0
        return StageResult("C4", Verdict.UNSCORED,
                           "bond imposed during construction; approach angle is not evidence",
                           meas)
    meas["imposed_bond"] = 0.0
    if math.isnan(ang):
        return StageResult("C4", Verdict.UNSCORED, "degenerate geometry", meas)
    ok = abs(ang - card.bd_target_deg) <= card.bd_primary_tol_deg
    return StageResult(
        "C4", Verdict.PASS if ok else Verdict.FAIL,
        f"Burgi-Dunitz {ang:.1f} deg at the electrophile "
        f"(target {card.bd_target_deg} +- {card.bd_primary_tol_deg})", meas)


# ---------------------------------------------------------------------------
# cascade driver and reporting
# ---------------------------------------------------------------------------
@dataclass
class CascadeResult:
    candidate: str
    program: str
    stages: Dict[str, StageResult] = field(default_factory=dict)
    #: Whether the supplied pose was the candidate, its approved adduct, or another molecule.
    pose_identity: str = POSE_EXACT
    pose_identity_reason: str = ""

    def verdict(self, stage: str) -> Verdict:
        r = self.stages.get(stage)
        return r.verdict if r else Verdict.UNSCORED

    @property
    def reached(self) -> List[str]:
        return [s for s in ("C1", "C2", "C3", "C4") if s in self.stages]


def run_cascade(
    smiles: str,
    card: ProgramCard,
    parent_smiles: Optional[str] = None,
    mol3d: Optional[Chem.Mol] = None,
    sg_pos: Optional[np.ndarray] = None,
    bond_declared: Optional[bool] = None,
) -> CascadeResult:
    """A candidate reaches stage n only if it passed 1..n-1; unconditional rates come from
    ``summarise``, which counts over all C1-valid candidates."""
    res = CascadeResult(candidate=smiles, program=card.name)
    res.stages["C1"] = c1_valid_ligand(smiles, parent_smiles)
    if not res.stages["C1"].passed:
        return res
    res.stages["C2"] = c2_warhead_retained(smiles, card)
    if not res.stages["C2"].passed:
        return res

    # IDENTITY BEFORE GEOMETRY. C3 and C4 measure the pose and credit the candidate, so the two
    # must be the same molecule (or the candidate and its approved adduct). A pose that is some
    # other molecule yields UNSCORED on both geometric stages -- never a pass, and never a fail
    # either, because the candidate's own geometry was never tested.
    ident, ident_why = check_pose_identity(mol3d, smiles, card)
    res.pose_identity = ident
    res.pose_identity_reason = ident_why
    if ident in (POSE_MISMATCH, POSE_UNREADABLE):
        meas = {"pose_identity_mismatch": 1.0}
        res.stages["C3"] = StageResult("C3", Verdict.UNSCORED,
                                       f"pose does not match the candidate: {ident_why}", meas)
        res.stages["C4"] = StageResult("C4", Verdict.UNSCORED,
                                       f"pose does not match the candidate: {ident_why}",
                                       dict(meas))
        return res

    res.stages["C3"] = c3_warhead_geometry(mol3d, sg_pos, card, bond_declared)
    if res.stages["C3"].verdict is Verdict.FAIL:
        return res
    res.stages["C4"] = c4_productive_placement(mol3d, sg_pos, card, bond_declared)
    return res


def summarise(results: Sequence[CascadeResult]) -> dict:
    """Conditional and unconditional rates with explicit unscored counts.

    An unscored candidate is never a failure in the conditional rate and never a success in the
    unconditional one. Pose coverage is reported beside C3/C4 so a low C4 cannot hide behind
    attrition.
    """
    n = len(results)
    c1_valid = [r for r in results if r.verdict("C1") is Verdict.PASS]
    out: dict = {
        "n_candidates": n,
        "n_valid_C1": len(c1_valid),
        "C1_pass_rate": (len(c1_valid) / n) if n else None,
    }
    for stage in ("C2", "C3", "C4"):
        reached = [r for r in results if stage in r.stages]
        p = sum(1 for r in reached if r.verdict(stage) is Verdict.PASS)
        f = sum(1 for r in reached if r.verdict(stage) is Verdict.FAIL)
        u = sum(1 for r in reached if r.verdict(stage) is Verdict.UNSCORED)
        scored = p + f
        out[f"n_reached_{stage}"] = len(reached)
        out[f"n_pass_{stage}"] = p
        out[f"n_fail_{stage}"] = f
        out[f"n_unscored_{stage}"] = u
        out[f"{stage}_conditional"] = (p / scored) if scored else None
        out[f"{stage}_unconditional"] = (p / len(c1_valid)) if c1_valid else None
    out["n_unscored_no_pose"] = sum(
        1 for r in results if r.stages.get("C3") and r.stages["C3"].reason == "no pose"
    )
    out["n_unscored_imposed_bond"] = sum(
        1 for r in results
        if r.stages.get("C4") and r.stages["C4"].measurements.get("imposed_bond") == 1.0
    )
    # A THIRD reason, and it means something different again from the other two: the pose exists
    # and is scoreable, it just is not this candidate's. Counted on its own so a mislabelled pose
    # archive cannot hide inside "no pose" and read as absent evidence.
    out["n_unscored_pose_mismatch"] = sum(
        1 for r in results if r.pose_identity in (POSE_MISMATCH, POSE_UNREADABLE))
    out["n_pose_adduct"] = sum(1 for r in results if r.pose_identity == POSE_ADDUCT)
    out["pose_coverage"] = (
        (len(c1_valid) - out["n_unscored_no_pose"]) / len(c1_valid) if c1_valid else None
    )
    out["note"] = (
        "Unscored is neither pass nor fail. Conditional rates divide by scored candidates only; "
        "unconditional rates divide by all C1-valid candidates. QED and MW are reported "
        "separately and are not cascade criteria. Geometry is scored only where the supplied pose "
        "IS the candidate or its approved covalent adduct; a pose of another molecule is unscored "
        "and counted in n_unscored_pose_mismatch."
    )
    return out
