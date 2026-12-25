"""Tests for the C1-C4 cascade, including the angle-by-construction regression (decision 6).

The central regression: the legacy Burgi-Dunitz metric measured the angle AT SG, between
(SG->C_beta) and (SG->C_alpha_cys). Whenever a builder places C_beta at ~1.85 A along the
anchor's own attack vector, that angle is fixed by construction and passes regardless of where
the rest of the warhead sits -- which is why it did not catch the collinear rotation bug. The
cascade measures at the electrophilic carbon instead, and refuses to score an imposed bond at all.

``test_angle_by_construction_*`` build the exact pathological geometry and assert the cascade does
not award it.
"""
import math
import os
import sys

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.covalentformer_eval.scoring.cascade import (  # noqa: E402
    BD_TOLERANCES_DEG,
    IMPOSED_BOND_MAX_A,
    PROGRAM_CARDS,
    ProgramCard,
    Verdict,
    c1_valid_ligand,
    c2_warhead_retained,
    c3_warhead_geometry,
    c4_productive_placement,
    classify_bond_regime,
    run_cascade,
    summarise,
)

ACRYL = "C=CC(=O)Nc1ccccc1"          # acrylamide warhead on an aniline body
NO_WARHEAD = "CCc1ccccc1"
CARD = PROGRAM_CARDS["ZAP70"]


def embed(smiles):
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(m, randomSeed=931)
    AllChem.MMFFOptimizeMolecule(m)
    return Chem.RemoveHs(m)


def place_warhead(smiles, sg, d_angstrom, angle_at_electrophile_deg):
    """Build a conformer whose electrophilic carbon sits ``d`` from ``sg`` with a chosen
    electrophile-centered angle. Returns (mol3d, sg)."""
    m = embed(smiles)
    patt = Chem.MolFromSmarts(CARD.warhead_smarts)
    beta, alpha = m.GetSubstructMatches(patt)[0][:2]
    conf = m.GetConformer()
    sg = np.asarray(sg, dtype=float)
    # put the electrophile d away from SG along +x
    cb = sg + np.array([d_angstrom, 0.0, 0.0])
    conf.SetAtomPosition(beta, Point3D(*cb))
    # place alpha so the angle at the electrophile between (->SG) and (->alpha) is as requested
    th = math.radians(angle_at_electrophile_deg)
    v_sg = (sg - cb) / np.linalg.norm(sg - cb)
    perp = np.array([0.0, 1.0, 0.0])
    perp = perp - np.dot(perp, v_sg) * v_sg
    perp /= np.linalg.norm(perp)
    v_a = math.cos(th) * v_sg + math.sin(th) * perp
    conf.SetAtomPosition(alpha, Point3D(*(cb + 1.33 * v_a)))
    return m, sg


# ---- C1 ----------------------------------------------------------------------


def test_c1_rejects_invalid_and_empty():
    assert c1_valid_ligand("").verdict is Verdict.FAIL
    assert c1_valid_ligand("not_smiles").verdict is Verdict.FAIL


def test_c1_rejects_fragmented_output():
    r = c1_valid_ligand("c1ccccc1.c1ccccc1.c1ccccc1.CC")
    assert r.verdict is Verdict.FAIL
    assert r.measurements["largest_fragment_fraction"] < 0.8


def test_c1_rejects_the_parent_itself():
    r = c1_valid_ligand(ACRYL, parent_smiles=ACRYL)
    assert r.verdict is Verdict.FAIL
    assert "parent" in r.reason


def test_c1_accepts_a_salt_within_tolerance():
    r = c1_valid_ligand("C=CC(=O)Nc1ccccc1.[Cl-]")
    assert r.verdict is Verdict.PASS      # chloride is a small share of heavy atoms


# ---- C2 ----------------------------------------------------------------------


def test_c2_requires_the_warhead():
    assert c2_warhead_retained(ACRYL, CARD).verdict is Verdict.PASS
    assert c2_warhead_retained(NO_WARHEAD, CARD).verdict is Verdict.FAIL


def test_c2_rejects_warhead_on_a_minor_fragment():
    r = c2_warhead_retained("C=CC(=O)N.c1ccc2c(c1)ccc1ccccc12", CARD)
    assert r.verdict is Verdict.FAIL
    assert "minor fragment" in r.reason
    assert r.measurements["warhead_matches_anywhere"] == 1.0
    assert r.measurements["warhead_matches_on_largest"] == 0.0


def test_c2_unsupported_warhead_is_unscored_not_failed():
    """Decision 3: unsupported chemistry is unscored with coverage reported."""
    nitrile = ProgramCard(name="nitrile_prog", warhead="nitrile")
    r = c2_warhead_retained("N#Cc1ccccc1", nitrile)
    assert r.verdict is Verdict.UNSCORED
    assert "not implemented" in r.reason


# ---- C3 ----------------------------------------------------------------------


def test_c3_without_pose_is_unscored():
    r = c3_warhead_geometry(None, np.zeros(3), CARD)
    assert r.verdict is Verdict.UNSCORED
    assert r.reason == "no pose"


def test_c3_without_anchor_is_unscored():
    m = embed(ACRYL)
    r = c3_warhead_geometry(m, None, CARD)
    assert r.verdict is Verdict.UNSCORED


def test_c3_prereaction_window_passes():
    m, sg = place_warhead(ACRYL, (0, 0, 0), 3.2, 107.0)
    r = c3_warhead_geometry(m, sg, CARD)
    assert r.verdict is Verdict.PASS
    assert r.measurements["d_elec_sg_A"] == pytest.approx(3.2, abs=0.01)


def test_c3_bonded_adduct_uses_bond_window_not_approach_window():
    """Decision 2: 1.7-3.0 A is not a universal criterion."""
    m, sg = place_warhead(ACRYL, (0, 0, 0), 1.81, 107.0)
    r = c3_warhead_geometry(m, sg, CARD, bond_declared=True)
    assert r.verdict is Verdict.PASS
    assert "bonded adduct" in r.reason
    assert r.measurements["regime_bonded"] == 1.0


def test_c3_far_pose_fails():
    m, sg = place_warhead(ACRYL, (0, 0, 0), 9.0, 107.0)
    r = c3_warhead_geometry(m, sg, CARD)
    assert r.verdict is Verdict.FAIL


def test_c3_gap_between_regimes_is_not_silently_passed():
    """2.2 A is too long for a bond and too short for the approach window."""
    m, sg = place_warhead(ACRYL, (0, 0, 0), 2.25, 107.0)
    r = c3_warhead_geometry(m, sg, CARD)
    assert r.verdict is Verdict.FAIL
    assert "neither a bond nor" in r.reason


# ---- C4: the angle-by-construction regression --------------------------------


def test_angle_by_construction_imposed_bond_is_unscored_not_passed():
    """THE regression. A bond placed at 1.85 A during construction must never be awarded
    productive geometry, however good the angle looks."""
    m, sg = place_warhead(ACRYL, (0, 0, 0), 1.85, 107.0)   # textbook-perfect angle
    r = c4_productive_placement(m, sg, CARD, bond_declared=True)
    assert r.verdict is Verdict.UNSCORED, "imposed geometry must not pass C4"
    assert r.measurements["imposed_bond"] == 1.0
    assert "imposed" in r.reason
    # the measurement is still reported
    assert r.measurements["bd_angle_at_electrophile_deg"] == pytest.approx(107.0, abs=1.0)


def test_angle_by_construction_without_declared_bond_still_unscored():
    """Even if the file does not declare the bond, a 1.85 A C-S distance is a formed bond and
    the approach angle is not evidence about the model."""
    m, sg = place_warhead(ACRYL, (0, 0, 0), 1.85, 107.0)
    r = c4_productive_placement(m, sg, CARD, bond_declared=None)
    assert r.verdict is Verdict.UNSCORED
    assert r.measurements["imposed_bond"] == 1.0


def test_c4_scores_a_genuine_prereaction_pose():
    m, sg = place_warhead(ACRYL, (0, 0, 0), 3.3, 107.0)
    r = c4_productive_placement(m, sg, CARD)
    assert r.verdict is Verdict.PASS
    assert r.measurements["imposed_bond"] == 0.0
    assert r.measurements["bd_deviation_deg"] < 2.0


def test_c4_fails_a_collinear_approach():
    """The collinear case the legacy SG-centered metric missed: angle ~180 deg."""
    m, sg = place_warhead(ACRYL, (0, 0, 0), 3.3, 179.0)
    r = c4_productive_placement(m, sg, CARD)
    assert r.verdict is Verdict.FAIL
    assert r.measurements["bd_deviation_deg"] > 60


def test_c4_sensitivity_grid_is_reported():
    """Decision 1: report at +-15, +-20, +-30."""
    m, sg = place_warhead(ACRYL, (0, 0, 0), 3.3, 107.0 + 25.0)
    r = c4_productive_placement(m, sg, CARD)
    assert r.measurements["bd_within_15deg"] == 0.0
    assert r.measurements["bd_within_20deg"] == 0.0
    assert r.measurements["bd_within_30deg"] == 1.0
    assert r.verdict is Verdict.PASS          # primary tolerance is 30
    for tol in BD_TOLERANCES_DEG:
        assert f"bd_within_{int(tol)}deg" in r.measurements


def test_c4_continuous_measurement_preserved():
    m, sg = place_warhead(ACRYL, (0, 0, 0), 3.3, 95.0)
    r = c4_productive_placement(m, sg, CARD)
    ang = r.measurements["bd_angle_at_electrophile_deg"]
    assert ang == pytest.approx(95.0, abs=1.0)


def test_c4_without_pose_is_unscored():
    assert c4_productive_placement(None, np.zeros(3), CARD).verdict is Verdict.UNSCORED


# ---- regime classification ---------------------------------------------------


def test_classify_regimes():
    assert classify_bond_regime(1.80, CARD) == "bonded"
    assert classify_bond_regime(IMPOSED_BOND_MAX_A, CARD) == "bonded"
    assert classify_bond_regime(3.0, CARD) == "prereaction"
    assert classify_bond_regime(2.3, CARD) == "ambiguous"
    assert classify_bond_regime(3.0, CARD, bond_declared=True) == "bonded"


# ---- cascade and reporting ---------------------------------------------------


def test_cascade_stops_at_first_failure():
    res = run_cascade(NO_WARHEAD, CARD)
    assert res.verdict("C1") is Verdict.PASS
    assert res.verdict("C2") is Verdict.FAIL
    assert "C3" not in res.stages and "C4" not in res.stages


def test_cascade_runs_through_with_a_pose():
    m, sg = place_warhead(ACRYL, (0, 0, 0), 3.3, 107.0)
    res = run_cascade(ACRYL, CARD, mol3d=m, sg_pos=sg)
    assert res.reached == ["C1", "C2", "C3", "C4"]
    assert res.verdict("C4") is Verdict.PASS


def test_summarise_separates_unscored_from_failed():
    m, sg = place_warhead(ACRYL, (0, 0, 0), 3.3, 107.0)
    good = run_cascade(ACRYL, CARD, mol3d=m, sg_pos=sg)
    noposed = run_cascade(ACRYL, CARD)                       # unscored at C3/C4
    broken = run_cascade("junk(", CARD)
    s = summarise([good, noposed, broken])
    assert s["n_candidates"] == 3
    assert s["n_valid_C1"] == 2
    assert s["n_unscored_C3"] == 1
    assert s["n_unscored_no_pose"] == 1
    # one scored pass of one scored candidate
    assert s["C4_conditional"] == pytest.approx(1.0)
    # but only half of the C1-valid candidates actually achieved it
    assert s["C4_unconditional"] == pytest.approx(0.5)


def test_unconditional_rate_does_not_credit_unscored():
    noposed = [run_cascade(ACRYL, CARD) for _ in range(4)]
    s = summarise(noposed)
    assert s["C4_unconditional"] == 0.0
    assert s["C4_conditional"] is None       # nothing was scored
    assert s["pose_coverage"] == 0.0


def test_imposed_bond_counted_in_summary():
    m, sg = place_warhead(ACRYL, (0, 0, 0), 1.85, 107.0)
    res = run_cascade(ACRYL, CARD, mol3d=m, sg_pos=sg, bond_declared=True)
    s = summarise([res])
    assert s["n_unscored_imposed_bond"] == 1
    assert s["C4_unconditional"] == 0.0      # never credited


def test_program_cards_exist_for_zap70_and_historical():
    assert "ZAP70" in PROGRAM_CARDS
    assert "historical_covalent" in PROGRAM_CARDS
    assert PROGRAM_CARDS["ZAP70"].anchor_residue == "CYS346"
    assert PROGRAM_CARDS["ZAP70"].supported


# ---------------------------------------------------------------------------
# Threshold provenance (approved 2026-12-24)
#
# Nothing pinned the default C-S window, so switching it changed scoring and the whole suite
# still passed. A threshold that can move without a single test noticing is a threshold nobody
# is guarding; these tests make a change deliberate rather than quiet.
# ---------------------------------------------------------------------------
def test_both_cs_windows_are_retained():
    """The legacy interval must survive for sensitivity reporting, not be replaced."""
    from src.covalentformer_eval.scoring.cascade import CS_BOND_WINDOWS
    assert CS_BOND_WINDOWS["legacy"] == (1.70, 1.95)
    assert CS_BOND_WINDOWS["candidate_2026_12_23"] == (1.60, 1.95)


def test_provisional_default_is_the_approved_candidate():
    """Approved as the PROVISIONAL default; a later change must update this test on purpose."""
    from src.covalentformer_eval.scoring.cascade import DEFAULT_CS_WINDOW, cs_bond_window
    assert DEFAULT_CS_WINDOW == "candidate_2026_12_23"
    assert cs_bond_window() == (1.60, 1.95)


def test_named_window_overrides_the_default():
    """Sensitivity analysis runs the legacy window by name, without editing module state."""
    from src.covalentformer_eval.scoring.cascade import cs_bond_window
    assert cs_bond_window("legacy") == (1.70, 1.95)


def test_unknown_window_name_raises():
    import pytest as _pytest
    from src.covalentformer_eval.scoring.cascade import cs_bond_window
    with _pytest.raises(KeyError):
        cs_bond_window("whatever_fits_the_result")


def test_widening_only_moved_the_lower_bound():
    """The withdrawn recommendation widened the UPPER bound; that tail was not warhead chemistry.

    Guards against reintroducing it: the two windows must share their upper bound.
    """
    from src.covalentformer_eval.scoring.cascade import CS_BOND_WINDOWS
    lo_a, hi_a = CS_BOND_WINDOWS["legacy"]
    lo_b, hi_b = CS_BOND_WINDOWS["candidate_2026_12_23"]
    assert hi_a == hi_b, "upper bound must not move: the >1.95 A tail is heme/nucleotide, not warhead"
    assert lo_b < lo_a
