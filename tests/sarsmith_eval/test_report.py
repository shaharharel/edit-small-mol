"""Tests for the Section 6 T1-T5 report tables."""
import json, os, tempfile
import pytest
from src.covalentformer_eval.report.tables import (
    REAL, FIXTURE, MIXED, NA_RENDER, PROVISIONAL_NOTE, ReportError, Table,
    fmt, rate_cell, t0_per_query, t1_generation_quality, t2_literature_recovery,
    t3_reasoning, t4_historical_programmes, t5_mol1, render_report, write_report,
)

def tbl(source=REAL, **kw):
    kw.setdefault("table_id", "TX"); kw.setdefault("title", "T")
    kw.setdefault("columns", ["a"]); kw.setdefault("rows", [{"a": 1}])
    return Table(source=source, **kw)

# --- provenance is mandatory and visible ------------------------------------------
def test_source_must_be_declared():
    with pytest.raises(ReportError, match="declared provenance"):
        tbl(source="probably_real")

def test_fixture_table_is_stamped_in_its_title():
    """A fixture table printing like a real one is the worst thing this suite could emit."""
    assert "[FIXTURE - NOT A REAL RESULT]" in tbl(source=FIXTURE).display_title

def test_mixed_table_is_stamped():
    assert "[PARTLY FIXTURE]" in tbl(source=MIXED).display_title

def test_real_table_is_not_stamped():
    assert tbl(source=REAL).display_title == "T"

def test_report_banner_when_any_table_is_fixture():
    r = render_report([tbl(source=REAL), tbl(source=FIXTURE)])
    assert "THIS REPORT CONTAINS FIXTURE DATA" in r

def test_no_banner_when_all_real():
    assert "FIXTURE DATA" not in render_report([tbl(source=REAL)])

# --- NA vs measured zero -------------------------------------------------------------
def test_none_renders_as_na():
    assert fmt(None) == NA_RENDER

def test_measured_zero_renders_as_zero():
    """'--' is unscoreable; '0.000' is a measured zero. Collapsing them destroys the
    distinction the scoring modules work to keep."""
    assert fmt(0.0) == "0.000"
    assert fmt(0.0) != NA_RENDER

def test_float_precision():
    assert fmt(0.123456) == "0.123"

def test_bool_renders_readably():
    assert fmt(True) == "yes" and fmt(False) == "no"

def test_int_and_str_pass_through():
    assert fmt(3) == "3" and fmt("x") == "x"

# --- rates always carry a denominator --------------------------------------------------
def test_rate_includes_denominator():
    assert rate_cell(3, 4) == "0.750 (3/4)"

def test_rate_na_on_zero_denominator():
    assert rate_cell(0, 0) == NA_RENDER

def test_rate_na_on_missing_numerator():
    assert rate_cell(None, 10) == NA_RENDER

def test_rate_zero_is_not_na():
    assert rate_cell(0, 10) == "0.000 (0/10)"

# --- T0 audit trail, and T1 generation quality -------------------------------------------
def test_t0_builds_audit_trail():
    """The per-query trail is T0: T1-T5 are the specified tables and must keep those numbers."""
    t = t0_per_query([{"query_id": "q1", "method": "m", "hit_D": 1, "hit_S": None}], REAL)
    assert t.table_id == "T0" and "query_id" in t.columns

def test_t0_renders_na_for_missing_level():
    t = t0_per_query([{"query_id": "q1", "hit_S": None}], REAL)
    assert NA_RENDER in t.render()

def test_t1_has_the_specified_generation_quality_columns():
    t = t1_generation_quality([], REAL)
    for c in ("method", "mode", "split", "attempts", "validity", "uniqueness", "novelty",
              "distinct_non_parent_yield", "diversity", "median_parent_distance_iqr"):
        assert c in t.columns, c

def test_t1_states_that_denominators_are_the_scheduled_budget():
    assert any("SCHEDULED" in c for c in t1_generation_quality([], REAL).caveats)

def test_t1_renders_median_with_iqr():
    t = t1_generation_quality([{"parent_distance_median": 0.4, "parent_distance_q1": 0.3,
                                "parent_distance_q3": 0.5}], REAL)
    assert t.rows[0]["median_parent_distance_iqr"] == "0.400 [0.300-0.500]"

def test_t1_missing_median_is_na_not_zero():
    t = t1_generation_quality([{"parent_distance_median": None}], REAL)
    assert t.rows[0]["median_parent_distance_iqr"] == NA_RENDER

# --- T2 requires an explicit budget -------------------------------------------------------
def test_t2_without_budget_refused():
    with pytest.raises(ReportError, match="requires an explicit budget"):
        t2_literature_recovery([], budget=None, source=REAL)

def test_t2_budget_in_title_and_notes():
    t = t2_literature_recovery([], budget=10, source=REAL)
    assert "k=10" in t.title and t.notes["budget"] == 10

def test_t2_has_every_specified_recovery_level():
    t = t2_literature_recovery([], budget=50, source=REAL)
    for c in ("hit_direct", "recall_direct", "hit_episode", "recall_episode",
              "hit_series", "recall_series", "hit_paper", "recall_paper",
              "incremental_series_hits", "incremental_paper_hits", "maxtan"):
        assert c in t.columns, c

def test_t2_carries_all_four_reference_levels_through():
    t = t2_literature_recovery([{"method": "m", "n": 9, "hit_D": 0.5, "hit_E": 0.4,
                                 "hit_S": None, "hit_P": 0.7}], budget=50, source=REAL)
    r = t.rows[0]
    assert r["hit_direct"] == 0.5 and r["hit_episode"] == 0.4 and r["hit_paper"] == 0.7
    assert r["hit_series"] is None

def test_t2_renders_unavailable_level_as_na_not_zero():
    t = t2_literature_recovery([{"method": "m", "hit_S": None}], budget=50, source=REAL)
    assert NA_RENDER in t.render()

def test_t2_states_maxtan_never_decides_a_hit():
    assert any("never decides a hit" in c for c in
               t2_literature_recovery([], budget=50, source=REAL).caveats)

# --- T3 ------------------------------------------------------------------------------------
def test_t3_names_paraphrase_as_the_control():
    t = t3_reasoning([], REAL)
    assert any("paraphrase" in c for c in t.caveats)

def test_t3_carries_case_redirection_scores():
    t = t3_reasoning([], REAL, case_scores=[{"case_id": "c1", "score_pp": 42.0,
                                             "p_a_given_a": 0.6, "p_a_given_b": 0.18,
                                             "drift": 0.02}])
    r = t.rows[0]
    assert r["case_group"] == "c1" and r["redirection_pp"] == 42.0
    assert r["paraphrase_drift"] == 0.02

def test_t3_marks_the_generic_arms_as_diagnostic():
    """The donor swap must be visibly separated from the case scores, not listed beside them."""
    t = t3_reasoning([{"intervention": "hypothesis_replacement", "n_pairs": 4}], REAL)
    assert t.rows[0]["case_group"].startswith("[diagnostic]")
    assert t.rows[0]["redirection_pp"] is None
    assert any("must not be" in c and "pooled" in c for c in t.caveats)

def test_t3_marks_pocket_rows_distinctly():
    t = t3_reasoning([], REAL, pocket_effects=[{"condition": "pocket_omitted", "n_pairs": 3}])
    assert t.rows[0]["case_group"] == "[pocket] pocket_omitted"

def test_t3_states_abstention_is_never_inferred():
    assert any("explicitly stated" in c for c in t3_reasoning([], REAL).caveats)

def test_t3_states_susceptibility_and_detection_are_not_summed():
    assert any("never summed" in c for c in t3_reasoning([], REAL).caveats)

# --- T4 --------------------------------------------------------------------------------------
def test_t4_carries_falsification_verdict():
    t = t3_reasoning([], REAL, pocket_effects=[{"condition":"counterfactual_pocket"}], falsification={"verdict": "not_reading_pocket", "note": "n"})
    assert any("not_reading_pocket" in c for c in t.caveats)
    assert t.notes["falsification"]["verdict"] == "not_reading_pocket"

def test_t4_explains_the_counterfactual_even_without_a_verdict():
    assert any("counterfactual" in c for c in t3_reasoning([], REAL, pocket_effects=[{"condition":"x"}]).caveats)

# --- T5 ----------------------------------------------------------------------------------------
def test_t4_reports_hit_rate_with_its_denominator():
    t = t4_historical_programmes(
        [{"programme": "P", "k": 100, "known_hits": 1, "known_scored": 2}], REAL)
    assert t.rows[0]["known_hit_at_100"] == "0.500 (1/2)"

def test_t4_label_states_the_actual_k():
    """A rate computed over a prefix of 2 may not be labelled @100 (v3 review, finding 6)."""
    t = t4_historical_programmes(
        [{"programme": "P", "k": 2, "known_hits": 1, "known_scored": 2}], REAL)
    assert t.rows[0]["known_hit_at_2"] == "0.500 (1/2)"
    assert not any("at_100" in c for c in t.columns)

def test_t4_separates_the_four_recovery_categories():
    """known / future / improved / unsuccessful are independent columns, plus n_unknown."""
    t = t4_historical_programmes([{"programme": "P", "k": 100}], REAL)
    for c in ("known_hit_at_100", "future_hit_at_100", "improved_hit_at_100",
              "unsuccessful_hit_at_100", "n_unknown",
              "best_measured_recovered_improvement", "evidence_coverage",
              "comparable_evidence_coverage", "improvement_criterion"):
        assert c in t.columns, c

def test_t4_states_the_corrected_replay_direction():
    """A step is scored against LATER successors; the old caveat said they were dropped."""
    cav = " ".join(t4_historical_programmes([], REAL).caveats)
    assert "published AFTER" in cav and "never appear in model inputs" in cav

def test_t4_states_that_a_later_compound_is_not_a_better_one():
    """The caveat must say what the column names now distinguish (v3 review, finding 1)."""
    cav = " ".join(t4_historical_programmes([], REAL).caveats)
    assert "published later is not thereby a better compound" in cav
    assert "never assigned to either outcome arm" in cav

def test_t4_keeps_mol1_out():
    assert any("Mol1 is NOT averaged" in c for c in t4_historical_programmes([], REAL).caveats)

def test_t5_warns_about_copying():
    assert any("copying, not designing" in c for c in t4_historical_programmes([], REAL).caveats)

def test_t5_carries_provisional_threshold_note():
    assert PROVISIONAL_NOTE in t4_historical_programmes([], REAL, provisional_thresholds=True).caveats

def test_t5_omits_note_when_validated():
    assert PROVISIONAL_NOTE not in t4_historical_programmes([], REAL, provisional_thresholds=False).caveats

def test_t4_hit_rate_na_when_nothing_scoreable():
    t = t4_historical_programmes(
        [{"programme": "P", "k": 100, "known_hits": 0, "known_scored": 0}], REAL)
    assert t.rows[0]["known_hit_at_100"] == NA_RENDER

# --- T5 is Mol1 alone --------------------------------------------------------------------
def test_t5_reports_c1_to_c4_counts():
    t = t5_mol1([{"method": "m", "attempts": 50, "c1": 30, "c2": 12, "c3": 4, "c4": 1,
                  "distinct_c4": 1, "unscored": 2}], REAL)
    r = t.rows[0]
    assert (r["c1"], r["c2"], r["c3"], r["c4"]) == (30, 12, 4, 1)
    assert r["unscored"] == 2

def test_t5_refuses_to_be_averaged_into_programmes():
    assert any("never averaged" in c.lower() for c in t5_mol1([], REAL).caveats)

def test_t5_states_the_canonical_anchor_residue():
    assert any("CYS346" in c for c in t5_mol1([], REAL).caveats)

def test_t5_states_the_retraction():
    cav = " ".join(t5_mol1([], REAL).caveats)
    assert "0.469" in cav and "RETRACTED" in cav and "0.723" in cav

def test_t5_states_c4_is_unvalidated():
    assert any("UNVALIDATED" in c for c in t5_mol1([], REAL).caveats)

# --- writing -------------------------------------------------------------------------------------
def test_write_report_emits_markdown_and_json():
    with tempfile.TemporaryDirectory() as d:
        md, js = os.path.join(d, "r.md"), os.path.join(d, "r.json")
        write_report([tbl(source=FIXTURE)], md, js)
        assert "[FIXTURE" in open(md).read()
        assert json.load(open(js))["tables"][0]["source"] == FIXTURE

def test_render_includes_caveats():
    t = tbl(source=REAL); t.caveats = ["careful"]
    assert "> careful" in t.render()
