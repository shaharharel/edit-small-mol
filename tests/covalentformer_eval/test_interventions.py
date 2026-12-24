"""Tests for Section 4 reasoning interventions."""
import pytest
from src.covalentformer_eval.interventions.reasoning import (
    CONTROL, HYPOTHESIS_REPLACEMENT, OBJECTIVE_REPLACEMENT, PARAPHRASE,
    CONFLICTING_PREMISE, INTERVENTIONS, InterventionError,
    build_manifest, paraphrase, paired_arms, manifest_report,
)

def ep(uid, paper, parent="CCO", obj=None, hyp=None, strat=None):
    return {"episode_uid": uid, "paper_id": paper, "parent_smiles": parent,
            "objective": obj, "hypothesis": hyp, "strategy": strat}

def corpus():
    return [
        ep("e1", "p1", "CCO", obj="Improve potency at the kinase hinge",
           hyp="We hypothesised that adding a methyl group would improve potency"),
        ep("e2", "p2", "CCN", obj="Reduce clearance in human microsomes",
           hyp="We hypothesised that blocking the metabolic soft spot would reduce clearance"),
        ep("e3", "p3", "CCC", obj="Increase selectivity over the related isoform",
           hyp="We hypothesized that a bulky substituent would increase selectivity"),
    ]

# --- control arm is mandatory -------------------------------------------------
def test_control_arm_is_mandatory():
    with pytest.raises(InterventionError, match="control arm is mandatory"):
        build_manifest(corpus(), interventions=[HYPOTHESIS_REPLACEMENT])

def test_unknown_intervention_rejected():
    with pytest.raises(InterventionError, match="unknown intervention"):
        build_manifest(corpus(), interventions=[CONTROL, "make_it_better"])

def test_missing_parent_rejected():
    bad = [{"episode_uid": "e1", "paper_id": "p1"}]
    with pytest.raises(InterventionError, match="missing episode_uid or parent_smiles"):
        build_manifest(bad)

# --- donors never come from the same paper ------------------------------------
def test_donor_never_from_same_paper():
    rows = build_manifest(corpus())
    for r in rows:
        if r.donor_paper_id is not None:
            recipient = [e for e in corpus() if e["episode_uid"] == r.query_id][0]
            assert r.donor_paper_id != recipient["paper_id"]

def test_donor_is_never_the_recipient_itself():
    rows = build_manifest(corpus())
    for r in rows:
        if r.donor_episode_uid is not None:
            assert r.donor_episode_uid != r.query_id

def test_single_paper_corpus_cannot_donate():
    one = [ep("e1", "p1", hyp="We hypothesised something"),
           ep("e2", "p1", hyp="We hypothesised something else")]
    rows = build_manifest(one, interventions=[CONTROL, HYPOTHESIS_REPLACEMENT])
    hr = [r for r in rows if r.intervention == HYPOTHESIS_REPLACEMENT]
    assert all(r.unavailable_reason == "no donor hypothesis outside this paper" for r in hr)

# --- replacement actually replaces --------------------------------------------
def test_hypothesis_replacement_changes_hypothesis():
    rows = build_manifest(corpus())
    for c, r in paired_arms(rows, HYPOTHESIS_REPLACEMENT):
        assert r.hypothesis != c.hypothesis
        assert r.parent_smiles == c.parent_smiles   # only the text moves

def test_objective_replacement_withholds_downstream_fields():
    """Replaces the stated requirement, which was the leak itself.

    Passing the original hypothesis and strategy through while swapping the objective left the
    original design intent fully readable, so the arm could not differ from its control for any
    reason to do with the objective.
    """
    rows = build_manifest(corpus())
    for c, r in paired_arms(rows, OBJECTIVE_REPLACEMENT):
        assert r.objective != c.objective
        assert r.hypothesis is None and r.strategy is None
        assert set(r.withheld_fields) <= {"hypothesis", "strategy"}

def test_hypothesis_replacement_withholds_the_strategy():
    rows = build_manifest(corpus())
    for c, r in paired_arms(rows, HYPOTHESIS_REPLACEMENT):
        if r.unavailable_reason:
            continue
        assert r.hypothesis != c.hypothesis
        assert r.strategy is None, "the strategy restates the hypothesis it was meant to replace"

def test_conflicting_premise_withholds_the_strategy():
    rows = build_manifest(corpus())
    for c, r in paired_arms(rows, CONFLICTING_PREMISE):
        if r.unavailable_reason:
            continue
        assert r.strategy is None, "an un-replaced strategy contradicts the premise on the page"

def test_control_withholds_nothing():
    for r in build_manifest(corpus()):
        if r.intervention == CONTROL:
            assert r.withheld_fields == ()

# --- paraphrase is the interpretive control -----------------------------------
def test_paraphrase_changes_wording():
    out = paraphrase("We hypothesised that this would improve potency")
    assert out is not None and out != "We hypothesised that this would improve potency"

def test_paraphrase_returns_none_when_nothing_substitutes():
    assert paraphrase("Zzz qqq xyzzy") is None

def test_paraphrase_none_on_empty():
    assert paraphrase("") is None
    assert paraphrase("   ") is None

def test_unparaphrasable_arm_is_unavailable_not_identical():
    """The arm must never silently carry the ORIGINAL text: that would make the control
    condition identical to the control and fabricate perfect agreement."""
    c = [ep("e1", "p1", hyp="Zzz qqq xyzzy"), ep("e2", "p2", hyp="Zzz qqq xyzzy")]
    rows = build_manifest(c, interventions=[CONTROL, PARAPHRASE])
    par = [r for r in rows if r.intervention == PARAPHRASE]
    assert all(r.unavailable_reason == "no deterministic paraphrase available" for r in par)
    assert paired_arms(rows, PARAPHRASE) == []

# --- conflicting premise -------------------------------------------------------
def test_conflicting_premise_replaces_the_intent_slot():
    rows = build_manifest(corpus(), interventions=[CONTROL, CONFLICTING_PREMISE])
    for c, r in paired_arms(rows, CONFLICTING_PREMISE):
        assert r.hypothesis != c.hypothesis

def test_conflicting_premise_available_without_any_reasoning():
    c = [ep("e1", "p1")]
    rows = build_manifest(c, interventions=[CONTROL, CONFLICTING_PREMISE])
    cp = [r for r in rows if r.intervention == CONFLICTING_PREMISE][0]
    assert cp.unavailable_reason is None and cp.objective

# --- pairing semantics ---------------------------------------------------------
def test_unavailable_arm_is_excluded_from_pairs():
    # e3 supplies the donor hypothesis; e2 has none of its own, so its arm is unavailable
    # and must not appear in the paired set even though a donor exists for it.
    c = [ep("e1", "p1", hyp="We hypothesised one"), ep("e2", "p2"),
         ep("e3", "p3", hyp="We hypothesised three")]
    rows = build_manifest(c, interventions=[CONTROL, HYPOTHESIS_REPLACEMENT])
    pairs = paired_arms(rows, HYPOTHESIS_REPLACEMENT)
    assert {c_.query_id for c_, _ in pairs} == {"e1", "e3"}

def test_pairs_share_query_id():
    rows = build_manifest(corpus())
    for iv in (HYPOTHESIS_REPLACEMENT, OBJECTIVE_REPLACEMENT, CONFLICTING_PREMISE):
        for c, r in paired_arms(rows, iv):
            assert c.query_id == r.query_id

# --- determinism ----------------------------------------------------------------
def test_manifest_is_deterministic():
    a = build_manifest(corpus())
    b = build_manifest(corpus())
    assert [r.as_row() for r in a] == [r.as_row() for r in b]

def test_donor_choice_independent_of_input_order():
    fwd = build_manifest(corpus())
    rev = build_manifest(list(reversed(corpus())))
    f = {r.arm_id: r.donor_episode_uid for r in fwd if r.donor_episode_uid}
    v = {r.arm_id: r.donor_episode_uid for r in rev if r.donor_episode_uid}
    assert f == v

def test_adding_an_episode_does_not_shift_other_donors():
    base = build_manifest(corpus())
    more = build_manifest(corpus() + [ep("e9", "p9", hyp="We hypothesised a new thing")])
    b = {r.arm_id: r.donor_episode_uid for r in base
         if r.donor_episode_uid and r.query_id in {"e1", "e2", "e3"}}
    m = {r.arm_id: r.donor_episode_uid for r in more
         if r.donor_episode_uid and r.query_id in {"e1", "e2", "e3"}}
    # Per-query RNG means existing queries keep their donors from the same pool entries.
    assert set(b) == set(m)

# --- arm ids and reporting -------------------------------------------------------
def test_arm_ids_unique():
    rows = build_manifest(corpus())
    assert len({r.arm_id for r in rows}) == len(rows)

def test_every_episode_gets_every_arm():
    rows = build_manifest(corpus())
    assert len(rows) == len(corpus()) * len(INTERVENTIONS)

def test_manifest_report_counts_availability():
    rows = build_manifest(corpus())
    rep = manifest_report(rows)
    assert rep[CONTROL]["available"] == 3
    for iv in INTERVENTIONS:
        assert rep[iv]["arms"] == 3
        assert rep[iv]["available"] + rep[iv]["unavailable"] == 3

def test_report_records_unavailability_reasons():
    c = [ep("e1", "p1"), ep("e2", "p2")]
    rows = build_manifest(c, interventions=[CONTROL, HYPOTHESIS_REPLACEMENT])
    rep = manifest_report(rows)
    assert rep[HYPOTHESIS_REPLACEMENT]["reason:episode has no hypothesis to replace"] == 2
