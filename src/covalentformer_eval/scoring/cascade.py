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
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if not frags:
        return None
    return max(frags, key=lambda m: m.GetNumHeavyAtoms())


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
        p = Chem.MolFromSmiles(parent_smiles)
        if p is not None and Chem.MolToSmiles(p) == Chem.MolToSmiles(mol):
            return StageResult("C1", Verdict.FAIL, "output is the parent", meas)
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
    largest = _largest_fragment(mol)
    n_any = len(mol.GetSubstructMatches(patt)) if patt else 0
    n_largest = len(largest.GetSubstructMatches(patt)) if (patt and largest) else 0
    meas = {"warhead_matches_anywhere": float(n_any),
            "warhead_matches_on_largest": float(n_largest)}
    if n_largest == 0:
        why = ("warhead present only on a minor fragment" if n_any
               else "no programme warhead present")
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
