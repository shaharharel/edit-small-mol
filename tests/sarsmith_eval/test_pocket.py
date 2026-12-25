"""Tests for Section 8 pocket-awareness experiments."""
import pytest
from src.covalentformer_eval.interventions.pocket import (
    POCKET_GIVEN, POCKET_OMITTED, CONSENSUS_GEOMETRY, ALTERNATIVE_POSE,
    COUNTERFACTUAL_POCKET, POCKET_CONDITIONS, PocketError,
    build_manifest, paired_arms, manifest_report, sequence_identity,
    is_same_protein, falsification_check,
)

SEQ_A = "MKVLAAGIVGLSTAAQ" * 4
SEQ_B = "PQRWYTCDEFGHIKLN" * 4
SEQ_A2 = SEQ_A[:-1] + "W"          # near-identical to A

def q(qid, tgt, seq, exp="exp.cif", pred=None, alt=None, parent="CCO"):
    return {"query_id": qid, "target_id": tgt, "sequence": seq, "parent_smiles": parent,
            "pocket_experimental": exp, "pocket_predicted": pred, "pocket_alt_pose": alt}

def corpus():
    return [q("q1", "T1", SEQ_A, pred="pred1.cif", alt="alt1.cif"),
            q("q2", "T2", SEQ_B, pred="pred2.cif", alt="alt2.cif")]

# --- structure of the manifest -------------------------------------------------
def test_pocket_given_is_mandatory():
    with pytest.raises(PocketError, match="pocket_given is mandatory"):
        build_manifest(corpus(), conditions=[POCKET_OMITTED])

def test_unknown_condition_rejected():
    with pytest.raises(PocketError, match="unknown pocket condition"):
        build_manifest(corpus(), conditions=[POCKET_GIVEN, "pocket_vibes"])

def test_missing_parent_rejected():
    with pytest.raises(PocketError, match="missing query_id or parent_smiles"):
        build_manifest([{"query_id": "q1"}])

def test_every_query_gets_every_condition():
    rows = build_manifest(corpus())
    assert len(rows) == len(corpus()) * len(POCKET_CONDITIONS)

def test_arm_ids_unique():
    rows = build_manifest(corpus())
    assert len({r.arm_id for r in rows}) == len(rows)

# --- omitted is the one legitimate empty arm -----------------------------------
def test_omitted_has_no_asset_and_is_available():
    rows = build_manifest(corpus())
    om = [r for r in rows if r.condition == POCKET_OMITTED]
    assert all(r.pocket_asset is None and r.unavailable_reason is None for r in om)

def test_missing_asset_is_unavailable_not_downgraded_to_omitted():
    """A missing pocket file must never be served as 'pocket omitted': that would turn an
    infrastructure gap into a scientific condition."""
    rows = build_manifest([q("q1", "T1", SEQ_A, exp=None), q("q2", "T2", SEQ_B)])
    g = [r for r in rows if r.condition == POCKET_GIVEN and r.query_id == "q1"][0]
    assert g.unavailable_reason == "no experimental pocket for this query"
    assert g.condition == POCKET_GIVEN   # not rewritten to POCKET_OMITTED

def test_missing_predicted_geometry_is_unavailable():
    rows = build_manifest([q("q1", "T1", SEQ_A, pred=None), q("q2", "T2", SEQ_B)])
    c = [r for r in rows if r.condition == CONSENSUS_GEOMETRY and r.query_id == "q1"][0]
    assert c.unavailable_reason == "no predicted/consensus geometry for this query"
    assert c.pocket_asset is None

def test_missing_alt_pose_is_unavailable():
    rows = build_manifest([q("q1", "T1", SEQ_A, alt=None), q("q2", "T2", SEQ_B)])
    a = [r for r in rows if r.condition == ALTERNATIVE_POSE and r.query_id == "q1"][0]
    assert a.unavailable_reason == "no alternative pose for this query"

def test_sources_are_labelled():
    rows = build_manifest(corpus())
    src = {r.condition: r.pocket_source for r in rows if r.query_id == "q1"}
    assert src[POCKET_GIVEN] == "experimental"
    assert src[CONSENSUS_GEOMETRY] == "predicted"
    assert src[ALTERNATIVE_POSE] == "alternative_pose"

# --- counterfactual must be a genuinely different protein ----------------------
def test_counterfactual_comes_from_different_protein():
    rows = build_manifest(corpus())
    cf = [r for r in rows if r.condition == COUNTERFACTUAL_POCKET]
    for r in cf:
        assert r.counterfactual_target_id is not None
        assert r.counterfactual_target_id != r.target_id

def test_counterfactual_refuses_near_identical_sequence():
    """An ortholog masquerading as a counterfactual would understate the effect."""
    rows = build_manifest([q("q1", "T1", SEQ_A), q("q2", "T2", SEQ_A2)])
    cf = [r for r in rows if r.condition == COUNTERFACTUAL_POCKET]
    assert all(r.unavailable_reason and "sufficiently different" in r.unavailable_reason
               for r in cf)

def test_counterfactual_refuses_when_sequence_unknown():
    rows = build_manifest([{"query_id": "q1", "parent_smiles": "CCO", "target_id": "T1",
                            "pocket_experimental": "a.cif"},
                           {"query_id": "q2", "parent_smiles": "CCN", "target_id": "T2",
                            "pocket_experimental": "b.cif"}])
    cf = [r for r in rows if r.condition == COUNTERFACTUAL_POCKET]
    assert all(r.unavailable_reason for r in cf)

def test_counterfactual_single_query_unavailable():
    rows = build_manifest([q("q1", "T1", SEQ_A)])
    cf = [r for r in rows if r.condition == COUNTERFACTUAL_POCKET][0]
    assert cf.unavailable_reason is not None

# --- sequence identity helpers --------------------------------------------------
def test_identical_sequences():
    assert sequence_identity(SEQ_A, SEQ_A) == 1.0
    assert is_same_protein(SEQ_A, SEQ_A)

def test_different_sequences():
    assert sequence_identity(SEQ_A, SEQ_B) < 0.9
    assert not is_same_protein(SEQ_A, SEQ_B)

def test_empty_sequence_is_not_same_protein():
    assert sequence_identity("", SEQ_A) == 0.0
    assert not is_same_protein("", "")

def test_near_identical_is_same_protein():
    assert is_same_protein(SEQ_A, SEQ_A2)

# --- pairing ---------------------------------------------------------------------
def test_pairs_share_query_id():
    rows = build_manifest(corpus())
    for cond in (POCKET_OMITTED, CONSENSUS_GEOMETRY, ALTERNATIVE_POSE):
        for b, r in paired_arms(rows, cond):
            assert b.query_id == r.query_id and b.condition == POCKET_GIVEN

def test_unavailable_base_excludes_the_pair():
    rows = build_manifest([q("q1", "T1", SEQ_A, exp=None, pred="p.cif"), q("q2", "T2", SEQ_B)])
    assert all(b.query_id != "q1" for b, _ in paired_arms(rows, CONSENSUS_GEOMETRY))

# --- reporting --------------------------------------------------------------------
def test_report_counts_and_reasons():
    rows = build_manifest([q("q1", "T1", SEQ_A, pred=None), q("q2", "T2", SEQ_B, pred=None)])
    rep = manifest_report(rows)
    assert rep[CONSENSUS_GEOMETRY]["unavailable"] == 2
    assert rep[CONSENSUS_GEOMETRY]["reason:no predicted/consensus geometry for this query"] == 2

def test_report_covers_every_condition():
    rep = manifest_report(build_manifest(corpus()))
    assert set(rep) == set(POCKET_CONDITIONS)

# --- falsification ------------------------------------------------------------------
def test_falsification_flags_a_model_ignoring_the_pocket():
    v = falsification_check(counterfactual_delta=0.004, omitted_delta=0.005)
    assert v["verdict"] == "not_reading_pocket"

def test_falsification_accepts_discrimination():
    v = falsification_check(counterfactual_delta=0.12, omitted_delta=0.02)
    assert v["verdict"] == "discriminates"

def test_falsification_unavailable_without_both_arms():
    assert falsification_check(None, 0.02)["verdict"] == "unavailable"
    assert falsification_check(0.1, None)["verdict"] == "unavailable"

def test_determinism():
    a = build_manifest(corpus()); b = build_manifest(corpus())
    assert [r.as_row() for r in a] == [r.as_row() for r in b]
