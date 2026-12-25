"""The reasoning characteriser, and proof its load-bearing metric can fire.

A metric that never fires is indistinguishable from a clean result. The generic-reasoning
detector reporting zero is only meaningful if it is shown to report non-zero on reasoning that
IS generic, so that case is constructed explicitly.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from sarsmith_eval.baselines.reasoning_report import characterise, extract_field  # noqa: E402


def _rows(pairs):
    return [{"query_id": q, "attempts": [{"raw_text": t} for t in ts]} for q, ts in pairs]


def test_generic_reasoning_FIRES_when_the_same_hypothesis_spans_unrelated_queries():
    same = "<hypothesis>Add a polar group to improve potency.</hypothesis><product>CCO</product>"
    r = characterise(_rows([("q1", [same]), ("q2", [same]), ("q3", [same])]))
    g = r["generic_reasoning"]
    assert g["n_hypotheses_shared_across_queries"] == 1
    assert g["max_queries_one_hypothesis_spans"] == 3, (
        "the detector must count the QUERIES a hypothesis spans; a model emitting one hypothesis "
        "for every query is the failure this metric exists to catch")
    assert g["queries_touched_by_a_shared_hypothesis"] == 3


def test_generic_reasoning_stays_silent_on_genuinely_distinct_reasoning():
    r = characterise(_rows([("q1", ["<hypothesis>Alpha reasoning here.</hypothesis>"]),
                            ("q2", ["<hypothesis>Beta reasoning instead.</hypothesis>"])]))
    assert r["generic_reasoning"]["n_hypotheses_shared_across_queries"] == 0
    assert r["generic_reasoning"]["max_queries_one_hypothesis_spans"] == 1


def test_repetition_within_ONE_query_is_not_counted_as_generic():
    """Repeating yourself for one query is low diversity; it is not query-independent reasoning.

    Conflating the two would let a low-diversity arm read as a generic-reasoning failure.
    """
    same = "<hypothesis>One idea.</hypothesis>"
    r = characterise(_rows([("q1", [same] * 9)]))
    assert r["generic_reasoning"]["n_hypotheses_shared_across_queries"] == 0
    assert r["per_query"][0]["distinct_hypothesis"] == 1
    assert r["per_query"][0]["n_hypothesis"] == 9


def test_unclosed_recovery_is_reported_and_not_silently_equivalent():
    """M0-HSY closes </hypothesis> 18% of the time; a corpus read loosely must say so."""
    r = characterise(_rows([("q1", ["<hypothesis>no closing tag<product>CCO</product>"])]))
    assert r["field_recovery"]["hypothesis"]["unclosed_recovered"] == 1
    assert "NOT equivalent" in r["recovery_note"]
    assert extract_field("<hypothesis>no closing tag<product>CCO</product>", "hypothesis") == \
        "no closing tag"


def test_extraction_prefers_the_closed_reading_when_one_exists():
    t = "<hypothesis>real</hypothesis> trailing junk <strategy>s</strategy>"
    assert extract_field(t, "hypothesis") == "real"


def test_duplication_vs_training_references_is_reported_as_a_floor():
    r = characterise(_rows([("q1", ["<product>CCO</product>", "<product>CCCC</product>"])]),
                     training_reference_smiles=["CCO"])
    d = r["duplication_vs_training_references"]
    assert d["n_products_matching_a_training_reference"] == 1
    assert "floor, not a rate" in d["note"], (
        "exact-string matching undercounts; the artifact must say so rather than let the number "
        "be read as a duplication rate")
