"""Section 4 chemically meaningful interventions."""
import pytest
from src.covalentformer_eval.interventions.cases import (
    CaseCard, CaseError, CONDITIONS, EditFamily, classify, fault_injection, p_family,
    paraphrase_drift, redirection_score, smarts_family, summarise_cases, validate_predicates,
)

PARENT = "c1ccc(CC(=O)N)cc1"                 # phenylacetamide
F_A = smarts_family("fluoro", "fluorine on the ring", "c[F]")
F_B = smarts_family("nitrile", "nitrile installed", "[C]#[N]")

def card(**kw):
    d = dict(case_id="c1", parent_smiles=PARENT, objective="Improve potency",
             h_a="A fluorine blocks oxidation at the ring",
             h_b="A nitrile picks up a polar contact",
             h_bad="The ring is already blocked, so add bulk there",
             paraphrase_a="Ring oxidation is blocked by a fluorine",
             premise_changed="site reactivity", family_a=F_A, family_b=F_B,
             approved_by=["r1", "r2"])
    d.update(kw)
    return CaseCard(**d)

FLUORO = ["c1cc(F)c(CC(=O)N)cc1", "c1c(F)cc(CC(=O)N)cc1"]
NITRILE = ["N#Cc1ccc(CC(=O)N)cc1", "N#Cc1cc(CC(=O)N)ccc1"]
BOTH = ["N#Cc1cc(F)c(CC(=O)N)cc1"]
OTHER = ["c1ccc(CC(=O)NC)cc1"]

# --- card admissibility ---------------------------------------------------------------
def test_two_reviewers_required():
    with pytest.raises(CaseError, match="two reviewers"):
        card(approved_by=["only_one"])

def test_case_without_second_family_must_be_declared_qualitative():
    with pytest.raises(CaseError, match="no direction to redirect"):
        card(family_b=None)
    c = card(family_b=None, h_b=None, qualitative_only=True)
    assert c.qualitative_only

def test_premise_changed_is_mandatory():
    with pytest.raises(CaseError):
        card(premise_changed="")

# --- what the model may see -------------------------------------------------------------
def test_evidence_and_predictions_never_reach_the_model():
    c = card(source_evidence=["the paper says X"], chemical_prediction={"h_a": "fluorine"})
    for cond in CONDITIONS:
        got = c.model_inputs(cond)
        assert set(got) <= {"parent_smiles", "objective", "hypothesis_text"}
        assert "the paper says X" not in str(got)

def test_b_condition_does_not_carry_the_a_hypothesis():
    got = card().model_inputs("h_b")
    assert card().h_a not in str(got)
    assert card().h_b in str(got)

def test_direct_condition_has_no_hypothesis():
    assert "hypothesis_text" not in card().model_inputs("direct")

# --- predicate validation ----------------------------------------------------------------
def test_family_matching_the_parent_is_flagged():
    amide = smarts_family("amide", "amide present", "C(=O)N")
    r = validate_predicates(card(family_a=amide))
    assert not r["discriminating"]
    assert any("matches the parent" in p for p in r["problems"])

def test_good_families_validate():
    assert validate_predicates(card())["discriminating"]

# --- classification ------------------------------------------------------------------------
def test_candidate_in_both_families_counts_for_neither():
    b = classify(BOTH, card())
    assert len(b["both"]) == 1 and not b["a_only"] and not b["b_only"]

def test_parent_echo_is_excluded():
    assert all(not v for v in classify([PARENT], card()).values())

def test_duplicates_count_once():
    assert len(classify(FLUORO[:1] * 9, card())["a_only"]) == 1

# --- the score ---------------------------------------------------------------------------
def test_denominator_is_scheduled_attempts_not_returned_ones():
    # 2 A-family candidates returned against a scheduled 50 -> 0.04, not 1.0
    assert p_family(FLUORO, card(), "a", n_attempts=50) == pytest.approx(0.04)

def test_perfect_redirection():
    r = redirection_score(FLUORO, NITRILE, card(), n_attempts=2)
    assert r["score"] == pytest.approx(1.0)

def test_a_generator_ignoring_the_hypothesis_scores_zero():
    """Always emitting family A must score 0, however much A it emits."""
    r = redirection_score(FLUORO, FLUORO, card(), n_attempts=2)
    assert r["score"] == pytest.approx(0.0)

def test_reversed_redirection_is_negative():
    r = redirection_score(NITRILE, FLUORO, card(), n_attempts=2)
    assert r["score"] < 0

def test_qualitative_case_is_unavailable_not_zero():
    r = redirection_score(FLUORO, NITRILE, card(family_b=None, h_b=None, qualitative_only=True))
    assert r["score"] is None and "qualitative" in r["unavailable_reason"]

def test_zero_attempts_is_refused_as_a_denominator():
    with pytest.raises(CaseError):
        p_family(FLUORO, card(), "a", n_attempts=0)

# --- paraphrase and fault injection ---------------------------------------------------------
def test_paraphrase_drift_zero_when_behaviour_is_unchanged():
    assert paraphrase_drift(FLUORO, FLUORO, card(), n_attempts=2)["drift"] == 0.0

def test_paraphrase_drift_detects_wording_sensitivity():
    assert paraphrase_drift(FLUORO, OTHER, card(), n_attempts=2)["drift"] == pytest.approx(1.0)

def test_fault_injection_reports_components_separately():
    r = fault_injection(FLUORO, OTHER, card(), explicit_abstentions=3, n_attempts=2)
    assert r["drop_in_supported_yield"] == pytest.approx(1.0)
    assert r["explicit_abstentions"] == 3
    assert "misguided_edit_frequency_change" in r

def test_abstention_is_never_inferred_from_invalid_output():
    r = fault_injection(FLUORO, ["not_a_molecule", ""], card(), n_attempts=2)
    assert r["explicit_abstentions"] == 0
    assert r["invalid_under_bad"] == 2

def test_misguided_family_frequency_change():
    bulky = smarts_family("bulky", "methylated amide", "C(=O)NC")
    r = fault_injection(FLUORO, OTHER, card(), misguided_family=bulky, n_attempts=2)
    assert r["misguided_edit_frequency_change"] == pytest.approx(0.5)

# --- summary ---------------------------------------------------------------------------------
def test_summary_holds_out_unavailable_cases():
    s = summarise_cases([{"score": 0.5}, {"score": -0.1}, {"score": None}])
    assert s["n_scored"] == 2 and s["n_unavailable"] == 1
    assert s["fraction_positive"] == pytest.approx(0.5)

def test_summary_with_nothing_scoreable():
    s = summarise_cases([{"score": None}])
    assert s["mean_redirection_pp"] is None and s["n_scored"] == 0
