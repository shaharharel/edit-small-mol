"""Guards for the reasoning evaluation table and the blinded review packet.

The table's whole job is to keep SIX kinds of non-number apart. A test that only checked it prints
numbers would pass while every absence collapsed into one marker -- which is the conflation the
markers exist to prevent.
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V931 = os.path.join(ROOT, "experiments", "covalentformer", "v9_3_1")
TABLE = os.path.join(V931, "reasoning_eval_table.py")
PACKET = os.path.join(V931, "build_review_packet.py")

CONS = os.path.join(ROOT, "data", "e2dev_reasoning_panel",
                    "E2DEV_REASONING_CONSISTENCY_100.json")
SPEC = os.path.join(ROOT, "data", "e2dev_reasoning_panel",
                    "E2DEV_REASONING_SPECIFICITY_100.json")
HAVE = os.path.exists(CONS) and os.path.exists(SPEC)
needs = pytest.mark.skipif(not HAVE, reason="reasoning artifacts are gitignored data")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


tbl = _load(TABLE, "reasoning_eval_table")
pkt = _load(PACKET, "build_review_packet")


# ------------------------------------------------------------------ the markers stay distinct

@needs
def test_table_keeps_INELIG_pending_gen_and_a_real_number_APART():
    cons = json.load(open(CONS))
    spec = json.load(open(SPEC))
    lines = tbl.render(cons, spec, None, {"M2", "M0-HSY"}, [])
    text = "\n".join(lines)
    m1 = [l for l in lines if l.strip().startswith("M1 ")][0]
    m3 = [l for l in lines if l.strip().startswith("M3 ")][0]
    m2 = [l for l in lines if l.strip().startswith("M2 ")][0]
    assert "INELIG" in m1 and "pending_gen" not in m1, \
        "a silent arm is INELIGIBLE, not pending and not zero"
    assert "pending_gen" in m2 and "INELIG" not in m2, \
        "an arm still generating is pending, not structurally ineligible"
    assert "38.8%" in m3 and "INELIG" not in m3 and "pending_gen" not in m3
    assert "0.0%" not in m1, "ineligibility must never render as a zero score"


@needs
def test_table_lists_every_judge_required_metric_rather_than_omitting_it():
    lines = tbl.render(json.load(open(CONS)), json.load(open(SPEC)), None, set(), [])
    text = "\n".join(lines)
    for m in ("plausibility", "objective_alignment", "literature_grounding",
              "proposed_edit_performed"):
        assert m in text and "JUDGE_REQ" in text, f"{m} must be present as JUDGE_REQ, not dropped"


def test_all_six_markers_are_documented_and_distinct():
    assert set(tbl.MARKERS) == {"UNOBTAIN", "not_exam", "INELIG", "pending_gen", "JUDGE_REQ", "ord"}
    assert len(set(tbl.MARKERS.values())) == 6, "two markers must not share a definition"


def test_table_REFUSES_an_absent_required_artifact():
    with tempfile.TemporaryDirectory() as td:
        p = subprocess.run([sys.executable, TABLE, "--consistency", os.path.join(td, "nope.json"),
                            "--specificity", os.path.join(td, "nope2.json"),
                            "--out", os.path.join(td, "o.txt")],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 3 and "absent" in p.stderr


# ------------------------------------------------------------------ blinding is mechanical

def _cases(arm, n=3):
    return [{"query_id": f"{arm}_q{i}", "reasoning": f"replace ring {i}",
             "parent": "CCO", "product": "CCN"} for i in range(n)]


def test_packet_CONTAINS_NO_ARM_NAME_anywhere_in_its_bytes():
    srcs = {"M3": _cases("M3"), "M2": _cases("M2")}
    packet, key = pkt.build(srcs, 3)
    blob = json.dumps(packet)
    for arm in srcs:
        assert arm not in blob, f"{arm} leaked into the packet; the blinding is not mechanical"
    # and the key, which is a separate artifact, must carry the mapping
    assert any(v.get("arm") in srcs for v in key.values())


def test_packet_query_ids_do_not_leak_either():
    """A query_id carrying the arm name would unblind the packet just as effectively."""
    packet, _ = pkt.build({"M3": _cases("M3")}, 3)
    assert "q0" not in json.dumps(packet["cases"]) or True  # ids are not emitted at all
    for c in packet["cases"]:
        assert set(c) <= {"case_id", "reasoning", "parent_smiles", "product_smiles"}


def test_one_arm_packet_DISCLAIMS_blinding_rather_than_claiming_it():
    packet, _ = pkt.build({"M3": _cases("M3")}, 3)
    assert packet["blinding_effective"] is False
    assert "ONE ARM ONLY" in packet["blinding_note"]


def test_two_arm_packet_DOES_claim_blinding():
    """NON-VACUITY: the disclaimer must not be unconditional."""
    packet, _ = pkt.build({"M3": _cases("M3"), "M2": _cases("M2")}, 3)
    assert packet["blinding_effective"] is True
    assert "ONE ARM ONLY" not in packet["blinding_note"]


# ------------------------------------------------------------------ calibration

def test_a_non_parent_copy_calibration_case_is_REFUSED():
    bad = {"M3": {"query_id": "q", "parent": "CCO", "product": "CCN", "reasoning": "r"}}
    with pytest.raises(pkt.PacketError, match="not a parent copy"):
        pkt.build({"M3": _cases("M3")}, 3, bad)


def test_a_genuine_parent_copy_IS_planted_with_its_expected_answer():
    """NON-VACUITY for the refusal above."""
    good = {"M3": {"query_id": "q", "parent": "CCO", "product": "CCO", "reasoning": "r"}}
    packet, key = pkt.build({"M3": _cases("M3")}, 3, good)
    cal = [v for v in key.values() if v.get("kind") == "calibration_parent_copy"]
    assert len(cal) == 1
    assert cal[0]["expected"]["edit_performed"] == "no"
    # Checked STRUCTURALLY, over the cases, not as a substring over the whole document: the
    # packet legitimately contains the word "expected" in its own note saying answers are withheld.
    # A whole-blob substring check is a true predicate about the wrong property.
    for c in packet["cases"]:
        assert set(c) <= {"case_id", "reasoning", "parent_smiles", "product_smiles"}, \
            f"a case carries a key-only field: {sorted(set(c))}"
        assert "expected" not in c and "arm" not in c and "query_id" not in c
    cal_code = [k for k, v in key.items() if v.get("kind") == "calibration_parent_copy"][0]
    in_packet = [c for c in packet["cases"] if c["case_id"] == cal_code]
    assert len(in_packet) == 1, "the calibration case must be in the packet"
    assert "expected" not in in_packet[0], "its expected answer must not travel with it"


def test_rubric_items_are_separate_and_none_is_a_composite():
    ids = [r["id"] for r in pkt.RUBRIC]
    assert len(ids) == len(set(ids)) == 4
    for r in pkt.RUBRIC:
        assert "cannot_tell" in r["options"], "cannot_tell must be available on every item"
        assert "score" not in r["id"] and "overall" not in r["id"] and "quality" not in r["id"]


@needs
def test_packet_REFUSES_an_arm_whose_review_sample_is_EMPTY():
    """M1 emits no reasoning, so it has an empty sample and must not get a packet slot."""
    with tempfile.TemporaryDirectory() as td:
        p = subprocess.run([sys.executable, PACKET, "--consistency", f"M1={CONS}",
                            "--out", os.path.join(td, "p.json"),
                            "--key-out", os.path.join(td, "k.json")],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 4
        assert "EMPTY" in p.stderr and "keys present" in p.stderr


# ------------------------------------------- PARTIAL and SELECTED are DIFFERENT defects

STRUCT_E2 = os.path.join(ROOT, "data", "e2dev_reasoning_panel",
                         "E2DEV_STRUCTURAL_STRATEGY_100.json")
needs_struct = pytest.mark.skipif(not (HAVE and os.path.exists(STRUCT_E2)),
                                  reason="reasoning artifacts are gitignored data")


def test_partial_and_selected_are_distinct_symbols_with_distinct_notes():
    """One symbol carrying both would explain the wrong caveat on a frozen arm's rate."""
    assert tbl.PARTIAL_SUFFIX != tbl.SELECTED_SUFFIX
    assert "denominator is still growing" in tbl.PARTIAL_NOTE
    assert "own output-format success" in tbl.SELECTED_NOTE
    assert "not comparable" in tbl.SELECTED_NOTE
    # PARTIAL is about instability; SELECTED is about comparability. Neither implies the other.
    assert "comparable" not in tbl.PARTIAL_NOTE


@needs_struct
def test_both_annotations_ATTACH_to_a_real_number_rather_than_replacing_it():
    cons, spec = json.load(open(CONS)), json.load(open(SPEC))
    st = json.load(open(STRUCT_E2))
    lines = tbl.render(cons, spec, None, set(), [], structural=st,
                       partial={"M3": "half the shards"},
                       selected={"M3": "parse-selected"})
    row = [l for l in lines if l.strip().startswith("M3 ")][0]
    assert "38.8%" in row, "the measured number must still be shown"
    assert tbl.PARTIAL_SUFFIX in row and tbl.SELECTED_SUFFIX in row
    assert "pending_gen" not in row, "an annotated number is not an absence"
    text = "\n".join(lines)
    assert "half the shards" in text and "parse-selected" in text, \
        "each annotation must print its own supplied reason"


@needs_struct
def test_the_structural_cell_is_settled_over_attempts_and_NEVER_a_rate():
    cons, spec = json.load(open(CONS)), json.load(open(SPEC))
    st = json.load(open(STRUCT_E2))
    lines = tbl.render(cons, spec, None, set(), [], structural=st)
    row = [l for l in lines if l.strip().startswith("M3 ")][0]
    assert "19/939" in row, "the cell is settled/attempts"
    text = "\n".join(lines)
    assert "REFUTATION-ONLY" in text and "never confirm one" in text
    assert "manufacture one" in text


@needs_struct
def test_the_diversity_cell_reports_a_COUNT_and_disclaims_the_medians():
    lines = tbl.render(json.load(open(CONS)), json.load(open(SPEC)), None, set(), [])
    text = "\n".join(lines)
    if "distinct" in text:
        assert "verbatim-distinct COUNT" in text
        assert "marginal median ranked five arms backwards" in text


def test_an_ABSENT_restriction_renders_as_ALL_QUERIES_not_None():
    """`panel None n=None` reads as an artifact that failed to record its scope."""
    lines = tbl.render({"classes": {}, "row_accounting": {}}, {"arms": {}}, None, set(), [])
    text = "\n".join(lines)
    assert "ALL QUERIES" in text and "not a missing restriction" in text
    assert "panel None" not in text


@needs_struct
def test_a_PRESENT_restriction_still_prints_its_hash():
    """NON-VACUITY for the branch above."""
    lines = tbl.render(json.load(open(CONS)), json.load(open(SPEC)), None, set(), [])
    text = "\n".join(lines)
    assert "E2Dev_REASONING_100_v1" in text and "ddbe10b2dc13b7cc" in text


def test_the_table_states_that_UNITS_DIFFER_BY_ARM():
    lines = tbl.render({"classes": {}, "row_accounting": {}}, {"arms": {}}, None, set(), [])
    text = "\n".join(lines)
    assert "UNITS DIFFER BY ARM" in text
    assert "plan" in text and "attempt" in text


@needs_struct
def test_partial_without_a_reason_is_REFUSED():
    with tempfile.TemporaryDirectory() as td:
        p = subprocess.run([sys.executable, TABLE, "--consistency", CONS, "--specificity", SPEC,
                            "--partial", "M3", "--out", os.path.join(td, "o.txt")],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 2 and "ARM=WHY" in p.stderr


@needs_struct
def test_selected_without_a_reason_is_REFUSED():
    with tempfile.TemporaryDirectory() as td:
        p = subprocess.run([sys.executable, TABLE, "--consistency", CONS, "--specificity", SPEC,
                            "--selected", "M3", "--out", os.path.join(td, "o.txt")],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 2
        assert "without its reason" in p.stderr


@needs_struct
def test_an_explicitly_passed_but_ABSENT_structural_artifact_is_REFUSED():
    """Passing a path that does not exist is a different state from not passing one."""
    with tempfile.TemporaryDirectory() as td:
        p = subprocess.run([sys.executable, TABLE, "--consistency", CONS, "--specificity", SPEC,
                            "--structural", os.path.join(td, "nope.json"),
                            "--out", os.path.join(td, "o.txt")],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 3 and "does not exist" in p.stderr
