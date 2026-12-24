"""Tests for Section 5 historical covalent programmes and ZAP70 Mol1."""
import json, os, tempfile
from datetime import date
import pytest
from src.covalentformer_eval.programs.historical import (
    ProgrammeError, ProgrammeStep, ZAP70_ANCHOR_RESIDUE, ZAP70_HONEST_BASELINE_MAE,
    ZAP70_RETRACTED_MAE, load_programme_card, build_steps, is_echo, score_step,
    echo_rate, summarise, assert_no_hindsight, check_mol1_split,
)

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
ASPIRIN_ALT = "O=C(O)c1ccccc1OC(C)=O"      # same molecule, written differently
OTHER = "CCOc1ccccc1C(=O)O"
THIRD = "CCCOc1ccccc1C(=O)O"

def step(refs, as_of="2020-01-01", parent=ASPIRIN):
    return ProgrammeStep(step_id="s1", programme="P", parent_smiles=parent,
                         as_of=date.fromisoformat(as_of), references=refs)

# --- echo detection: the dominant observed failure ------------------------------
def test_echo_detected_on_identical_smiles():
    assert is_echo(ASPIRIN, ASPIRIN)

def test_echo_detected_across_smiles_spelling():
    """A re-ordered SMILES for the same molecule is still the input returned."""
    assert is_echo(ASPIRIN_ALT, ASPIRIN)

def test_non_echo():
    assert not is_echo(OTHER, ASPIRIN)

def test_echo_on_unparseable_is_false():
    assert not is_echo("not_a_molecule", ASPIRIN)

def test_echoes_excluded_from_hits():
    """Echoing the parent must never count as recovering it."""
    s = step([{"smiles": ASPIRIN, "published": "2021-01-01"}])
    sc = score_step(s, [ASPIRIN, ASPIRIN_ALT])
    assert sc.n_echo == 2 and sc.n_unique == 0 and sc.hit is False

def test_echo_does_not_block_a_real_hit():
    s = step([{"smiles": OTHER, "published": "2021-01-01"}])
    sc = score_step(s, [ASPIRIN, OTHER])
    assert sc.n_echo == 1 and sc.hit is True and sc.best_rank == 1

def test_echo_rate_reported():
    s = step([{"smiles": OTHER, "published": "2021-01-01"}])
    sc = score_step(s, [ASPIRIN, OTHER])
    assert echo_rate([sc]) == 0.5

def test_echo_rate_none_without_attempts():
    s = step([{"smiles": OTHER, "published": "2019-01-01"}])
    assert echo_rate([score_step(s, [])]) is None

# --- hindsight ---------------------------------------------------------------------
def test_later_successor_is_the_prospective_reference():
    """A compound published after the cutoff is the hidden answer, not discarded hindsight.

    This replaces an earlier test asserting the opposite. Dropping later successors from scoring
    inverted the experiment: it left only compounds already public at the cutoff, so anticipating
    the programme's actual next move could never be credited.
    """
    s = step([{"smiles": OTHER, "published": "2021-06-01"}], as_of="2020-01-01")
    assert len(s.prospective_references()) == 1
    assert s.contemporaneous_references() == []

def test_reference_on_the_as_of_date_is_contemporaneous_not_prospective():
    s = step([{"smiles": OTHER, "published": "2020-01-01"}], as_of="2020-01-01")
    assert len(s.contemporaneous_references()) == 1
    assert s.prospective_references() == []

def test_later_successor_scores_in_prospective_replay():
    s = step([{"smiles": OTHER, "published": "2099-01-01"}], as_of="2020-01-01")
    assert score_step(s, [OTHER]).hit is True

def test_contemporaneous_compound_does_not_score_as_prospective():
    """Recovering something already public at the cutoff is not anticipation."""
    s = step([{"smiles": OTHER, "published": "2019-01-01"}], as_of="2020-01-01")
    sc = score_step(s, [OTHER])
    assert sc.hit is None and "as_of" in sc.na_reason
    assert score_step(s, [OTHER], mode="retrospective").hit is True

def test_the_two_modes_are_never_pooled():
    s = step([{"smiles": OTHER, "published": "2019-01-01"},
              {"smiles": THIRD, "published": "2021-01-01"}], as_of="2020-01-01")
    assert score_step(s, [OTHER], mode="prospective").hit is False
    assert score_step(s, [THIRD], mode="prospective").hit is True
    assert score_step(s, [OTHER], mode="retrospective").hit is True

def test_unknown_mode_refused():
    with pytest.raises(ValueError):
        score_step(step([]), [OTHER], mode="both")

def test_undated_reference_is_dropped():
    s = step([{"smiles": OTHER}])
    assert s.eligible_references() == []

def test_hindsight_report_counts_withheld_references_per_step():
    """The report now counts what must be WITHHELD FROM INPUTS, not what was dropped from scoring."""
    s = step([{"smiles": OTHER, "published": "2099-01-01"},
              {"smiles": THIRD, "published": "2019-01-01"}])
    assert assert_no_hindsight([s]) == {"s1": 1}

def test_step_without_as_of_rejected():
    card = {"programme": "P", "steps": [{"step_id": "s1", "parent_smiles": ASPIRIN}]}
    with pytest.raises(ProgrammeError, match="no as_of date"):
        build_steps(card)

# --- NA vs miss ----------------------------------------------------------------------
def test_no_eligible_reference_is_na_not_a_miss():
    sc = score_step(step([]), [OTHER])
    assert sc.hit is None and sc.na_reason

def test_generating_nothing_against_a_real_reference_is_a_miss():
    s = step([{"smiles": OTHER, "published": "2021-01-01"}])
    sc = score_step(s, [])
    assert sc.hit is False

def test_unparseable_reference_is_na():
    s = step([{"smiles": "???", "published": "2021-01-01"}])
    sc = score_step(s, [OTHER])
    assert sc.hit is None and "canonicalised" in sc.na_reason

# --- ranking and budget -----------------------------------------------------------------
def test_best_rank_is_first_match_among_unique():
    s = step([{"smiles": THIRD, "published": "2021-01-01"}])
    sc = score_step(s, [OTHER, THIRD])
    assert sc.best_rank == 2

def test_duplicates_do_not_consume_rank():
    s = step([{"smiles": THIRD, "published": "2021-01-01"}])
    sc = score_step(s, [OTHER, OTHER, THIRD])
    assert sc.best_rank == 2 and sc.n_unique == 2

def test_budget_truncates_attempts():
    s = step([{"smiles": THIRD, "published": "2021-01-01"}])
    assert score_step(s, [OTHER, THIRD], k=1).hit is False
    assert score_step(s, [OTHER, THIRD], k=2).hit is True

# --- programme cards are frozen config ----------------------------------------------------
def test_card_requires_steps():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "c.json"); json.dump({"programme": "P"}, open(p, "w"))
        with pytest.raises(ProgrammeError, match="missing 'steps'"):
            load_programme_card(p)

def test_zap70_card_rejects_stale_anchor():
    """Cys560 predates the May-2026 correction and must never be scored."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "c.json")
        json.dump({"programme": "ZAP70", "anchor_residue": "CYS560", "steps": []}, open(p, "w"))
        with pytest.raises(ProgrammeError, match="Cys560"):
            load_programme_card(p)

def test_zap70_card_accepts_canonical_anchor():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "c.json")
        json.dump({"programme": "ZAP70", "anchor_residue": ZAP70_ANCHOR_RESIDUE,
                   "steps": []}, open(p, "w"))
        assert load_programme_card(p)["anchor_residue"] == ZAP70_ANCHOR_RESIDUE

# --- Mol1 leakage guard ---------------------------------------------------------------------
def test_mol1_refuses_unchecked_split():
    with pytest.raises(ProgrammeError, match="leakage_checked"):
        check_mol1_split({})

def test_mol1_refuses_one_leg_pairs():
    """one_leg leakage is exactly what produced the retracted number."""
    with pytest.raises(ProgrammeError, match="one_leg"):
        check_mol1_split({"leakage_checked": True, "allows_one_leg_pairs": True})

def test_mol1_accepts_clean_split():
    check_mol1_split({"leakage_checked": True, "allows_one_leg_pairs": False})

def test_retracted_and_honest_baselines_are_distinct():
    assert ZAP70_RETRACTED_MAE < ZAP70_HONEST_BASELINE_MAE

# --- summary ------------------------------------------------------------------------------
def test_summary_separates_na_from_miss():
    a = score_step(step([{"smiles": OTHER, "published": "2021-01-01"}]), [OTHER])
    b = score_step(step([]), [OTHER])
    s = summarise([a, b])
    assert s["steps"] == 2 and s["scored"] == 1 and s["na"] == 1 and s["hits"] == 1
    assert s["hit_rate"] == 1.0

def test_summary_hit_rate_none_when_nothing_scoreable():
    s = summarise([score_step(step([]), [OTHER])])
    assert s["hit_rate"] is None and s["na"] == 1
