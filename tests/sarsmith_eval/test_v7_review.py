"""The v7 round (2026-12-24): declared prefixes are now EXERCISED, not only gated.

v6 pinned the grids and enforced them. MANIFEST.md §13 then recorded, honestly, that T5 renders
one row over the whole candidate list and that no T5 metric carries an ``@K`` label -- the seven
prefixes were enforced as *declared* and never *exercised*. Nothing was mislabelled by that,
because there was no ``@K`` in T5 to be wrong.

**The same gap was present in T1/T2, and was not recorded.** It was found by probing rather than
by reading: the shipped dry-run fixture was given a nested grid of its own
(``k_values = [1, 3, 5]``, all at or below its budget of 5) and the report came back with ONE
recovery table, at k=5.

    declared k_values      : [1, 3, 5]
    T2 tables rendered     : 1
    title                  : Historical literature recovery at k=5
    DISTINCT K ACTUALLY COMPUTED IN T2: [5]  (expected [1, 3, 5])

``cli.py`` built ``lit_prefixes`` from the manifest, passed it to ``_check_task_profile`` and to
nothing else; scoring took a single scalar ``budget``. So the budget gate proved the schedule was
*declared* correctly and nothing proved recovery was *computed* at 1, 10 and 50.

Both are closed here by SLICING WHAT IS ALREADY THERE. No prefix causes a generation, a docking
or a cofold: T5 slices the ordered candidate stream it already scored, and T1/T2 rescores the
attempts already in the prediction file. One ordered stream, cut at each K.

**Unscored is still not failed.** This is the thing most easily lost under slicing, and it is
lost in a flattering direction: a candidate that was never scored is not a candidate that failed,
and a per-prefix denominator that merges them reports a pass rate about a population that does not
exist. Every per-prefix row therefore carries ``n_unscored`` beside ``n_failed``, and the two plus
``n_qualified`` account for every attempt in the prefix.
"""
from __future__ import annotations

import json

import pytest

from src.covalentformer_eval.cli import run

from .test_v4_review import (
    FIXTURES, PARENT, REF_A, REF_B, WRONG, base_rows, manifest, pred, report,
)


# =============================================================================================
# helpers
# =============================================================================================
def _pose(name):
    meta = json.loads((FIXTURES / "poses.json").read_text())
    p = meta["poses"][name]
    return {"smiles": p["smiles"],
            "molblock": (FIXTURES / p["molblock_file"]).read_text(),
            "anchor_sg_xyz": p["anchor_sg_xyz"]}


#: FIVE candidates in a deliberate order, one per cascade disposition, so that no two prefixes of
#: this stream agree and a row that ignored its K would be caught by any of them.
#:
#:   index 0  pose_wide        6 A from the anchor      -> FAILED    (a measured C3 failure)
#:   index 1  no pose at all                            -> UNSCORED  (absent evidence)
#:   index 2  pose_prereaction 3 A, 107 deg             -> QUALIFIED (C4 PASS)
#:   index 3  pose_bonded      bond imposed at build    -> UNSCORED  (uncreditable evidence)
#:   index 4  not a molecule                            -> FAILED    (C1)
#:
#: Expected per prefix, and these are the numbers the tests below assert:
#:
#:   K=1   attempts 1  qualified 0  failed 1  unscored 0  distinct_c4 0
#:   K=3   attempts 3  qualified 1  failed 1  unscored 1  distinct_c4 1
#:   K=5   attempts 5  qualified 1  failed 2  unscored 2  distinct_c4 1
def mol1_graded(**over):
    pre, bonded, wide = _pose("pose_prereaction"), _pose("pose_bonded"), _pose("pose_wide")
    mol1 = {
        "programme_card": "ZAP70",
        "parent_smiles": "C=CC(=O)Nc1ccccc1",
        "split": {"leakage_checked": True, "allows_one_leg_pairs": False},
        "scheduled_attempts": 5,
        "k_values": [1, 3, 5],
        "methods": [
            {"method": "m_graded",
             "candidates": [
                 dict(wide, candidate_id="wide"),
                 {"smiles": "C=CC(=O)Nc1ccc(C#N)cc1", "candidate_id": "no_pose"},
                 dict(pre, candidate_id="pre"),
                 dict(bonded, candidate_id="bonded", bond_declared=True),
                 {"smiles": "not_a_molecule", "candidate_id": "junk"},
             ],
             "blinded_examples": 2},
        ],
    }
    mol1.update(over)
    return mol1


def t5_prefix_rows(tables):
    """The per-prefix rows, wherever T5 chooses to hang them."""
    t5 = tables["T5"]
    for sub in t5.get("subpanels") or []:
        if "prefix" in sub["table_id"].lower() or "prefix" in sub["title"].lower():
            return sub["rows"]
    return [r for r in t5["rows"] if r.get("k") is not None]


def by_k(rows, method=None):
    return {r["k"]: r for r in rows if method is None or r.get("method") == method}


# =============================================================================================
# TASK 1 -- T5 reports at every approved prefix
# =============================================================================================
class TestT5ReportsAtEveryDeclaredPrefix:
    def test_a_row_exists_at_every_declared_prefix(self, tmp_path):
        """§13: 'nothing in T5 is computed at a prefix today'. It is now."""
        t = report(tmp_path, manifest(mol1=mol1_graded()), base_rows())
        rows = t5_prefix_rows(t)
        assert sorted(r["k"] for r in rows) == [1, 3, 5], (
            "T5 declared the grid [1, 3, 5] and reported at "
            f"{sorted(r.get('k') for r in rows)}")

    def test_every_prefix_row_is_labelled_with_the_k_it_used(self, tmp_path):
        t = report(tmp_path, manifest(mol1=mol1_graded()), base_rows())
        rows = t5_prefix_rows(t)
        assert len(rows) == 3, "no per-prefix rows: the loop below would pass vacuously"
        for r in rows:
            assert r.get("k") is not None, "a prefix row with no @K label states no budget"
            assert r["n_attempts"] == r["k"], (
                f"row labelled @{r['k']} was computed over {r['n_attempts']} attempts")

    def test_the_prefix_is_the_first_n_of_the_one_ordered_stream(self, tmp_path):
        """The graded stream's dispositions, cut at each K. A row that ignored its slice, or took
        a different slice, cannot reproduce all three."""
        t = report(tmp_path, manifest(mol1=mol1_graded()), base_rows())
        rows = by_k(t5_prefix_rows(t))
        assert (rows[1]["n_qualified"], rows[1]["n_failed"], rows[1]["n_unscored"]) == (0, 1, 0)
        assert (rows[3]["n_qualified"], rows[3]["n_failed"], rows[3]["n_unscored"]) == (1, 1, 1)
        assert (rows[5]["n_qualified"], rows[5]["n_failed"], rows[5]["n_unscored"]) == (1, 2, 2)

    def test_distinct_qualifying_candidates_are_reported_and_nondecreasing(self, tmp_path):
        """Distinct, not raw: three of these candidates are the same molecule under three poses."""
        t = report(tmp_path, manifest(mol1=mol1_graded()), base_rows())
        rows = by_k(t5_prefix_rows(t))
        assert [rows[k]["distinct_c4_proposals"] for k in (1, 3, 5)] == [0, 1, 1]
        ks = sorted(rows)
        for a, b in zip(ks, ks[1:]):
            assert (rows[b]["distinct_c4_proposals"]
                    >= rows[a]["distinct_c4_proposals"]), (
                f"distinct proposals fell from @{a} to @{b}: a prefix dropped a candidate the "
                "shorter prefix had, so these are not slices of one ordered stream")

    def test_cascade_pass_rates_are_reported_at_each_prefix(self, tmp_path):
        t = report(tmp_path, manifest(mol1=mol1_graded()), base_rows())
        rows = t5_prefix_rows(t)
        assert len(rows) == 3, "no per-prefix rows: the loop below would pass vacuously"
        for r in rows:
            for stage in ("c1", "c2", "c3", "c4"):
                assert stage in r, f"prefix row @{r['k']} carries no {stage.upper()} rate"

    def test_geometry_coverage_is_reported_at_each_prefix(self, tmp_path):
        """Coverage is K-sensitive: @1 the one candidate has a pose, @3 one of three does not."""
        t = report(tmp_path, manifest(mol1=mol1_graded()), base_rows())
        rows = by_k(t5_prefix_rows(t))
        assert rows[1]["pose_coverage"] == 1.0
        assert rows[3]["pose_coverage"] == pytest.approx(2 / 3)
        assert rows[5]["pose_coverage"] == pytest.approx(3 / 4)   # 4 C1-valid, 1 with no pose


class TestT5KeepsUnscoredApartFromFailed:
    def test_n_unscored_sits_beside_n_failed_in_every_prefix_row(self, tmp_path):
        t = report(tmp_path, manifest(mol1=mol1_graded()), base_rows())
        rows = t5_prefix_rows(t)
        assert len(rows) == 3, "no per-prefix rows: the loop below would pass vacuously"
        for r in rows:
            assert "n_unscored" in r and "n_failed" in r, (
                f"prefix row @{r['k']} merges unscored into failed; a candidate that was never "
                "scored is not a candidate that failed")

    def test_every_attempt_in_the_prefix_is_accounted_for_exactly_once(self, tmp_path):
        """qualified + failed + unscored == the prefix length. A denominator that silently drops
        the unscored reports a pass rate about a population that does not exist."""
        t = report(tmp_path, manifest(mol1=mol1_graded()), base_rows())
        rows = t5_prefix_rows(t)
        assert len(rows) == 3, "no per-prefix rows: the loop below would pass vacuously"
        for r in rows:
            assert r["n_qualified"] + r["n_failed"] + r["n_unscored"] == r["n_attempts"], (
                f"@{r['k']}: {r['n_qualified']}+{r['n_failed']}+{r['n_unscored']} != "
                f"{r['n_attempts']}")

    def test_an_unscored_candidate_is_not_counted_as_a_failure(self, tmp_path):
        """@3 holds one no-pose candidate. It must not inflate n_failed, and the C4 rate must
        divide by the SCORED candidates only."""
        t = report(tmp_path, manifest(mol1=mol1_graded()), base_rows())
        r = by_k(t5_prefix_rows(t))[3]
        assert r["n_failed"] == 1, "the no-pose candidate was counted as a failure"
        assert r["n_unscored"] == 1
        assert r["c4"] == 1.0, (
            "C4 at this prefix divided by an unscored candidate: one candidate reached C4 and "
            "passed, one reached it with no pose and was never scored")

    def test_the_unscored_reasons_travel_with_each_prefix_row(self, tmp_path):
        """Absent evidence and uncreditable evidence are different findings about a run, and the
        prefix is where they separate: @3 has the missing pose, @5 adds the imposed bond."""
        t = report(tmp_path, manifest(mol1=mol1_graded()), base_rows())
        rows = by_k(t5_prefix_rows(t))
        assert rows[3]["unscored_no_pose"] == 1
        assert rows[3]["unscored_imposed_bond"] == 0
        assert rows[5]["unscored_no_pose"] == 1
        assert rows[5]["unscored_imposed_bond"] == 1


class TestT5FullStreamSummaryIsPreserved:
    def test_the_whole_stream_row_does_not_go_away(self, tmp_path):
        t = report(tmp_path, manifest(mol1=mol1_graded()), base_rows())
        whole = [r for r in t["T5"]["rows"] if r.get("k") is None]
        assert len(whole) == 1, "the full-stream summary was replaced by the per-prefix rows"
        assert whole[0]["attempts"] == 5

    def test_the_largest_prefix_agrees_with_the_whole_stream_row(self, tmp_path):
        """@K_max is the whole stream, so the two must agree. If they disagree the per-prefix
        path is computing something other than what T5 has always reported."""
        t = report(tmp_path, manifest(mol1=mol1_graded()), base_rows())
        whole = [r for r in t["T5"]["rows"] if r.get("k") is None][0]
        top = by_k(t5_prefix_rows(t))[5]
        assert top["n_attempts"] == whole["attempts"]
        assert top["distinct_c4_proposals"] == whole["distinct_c4_proposals"]
        for stage in ("c1", "c2", "c3", "c4"):
            assert top[stage] == whole[stage], f"{stage} disagrees at the top prefix"
        assert top["pose_coverage"] == whole["pose_coverage"]

    def test_t5_stays_one_top_level_table(self, tmp_path):
        """Two delivered reviewer test files index the report's tables BY POSITION. A sixth
        top-level table would silently repoint their t[4]/t[5]."""
        p = tmp_path / "p.jsonl"
        m = tmp_path / "m.json"
        from src.covalentformer_eval.io.predictions import write_predictions
        write_predictions(str(p), base_rows())
        m.write_text(json.dumps(manifest(mol1=mol1_graded())))
        run(str(p), str(m), str(tmp_path / "out"))
        data = json.loads((tmp_path / "out" / "report.json").read_text())
        ids = [t["table_id"] for t in data["tables"]]
        assert ids == ["T0", "T1", "T2", "T5"], (
            "the top-level table list changed shape; reviewer files index it by position")
        t5 = [t for t in data["tables"] if t["table_id"] == "T5"][0]
        assert [s["table_id"] for s in t5["subpanels"]] == ["T5-prefix"], (
            "the per-prefix rows must hang under T5, not beside it")


class TestT5PrefixesCostNoNewGeneration:
    def test_a_prefix_never_asks_for_more_candidates_than_were_delivered(self, tmp_path):
        """Every prefix is a slice of the delivered stream. A K above what came back is reported
        over what came back, never by generating more -- and the row says so."""
        mol1 = mol1_graded(scheduled_attempts=8, k_values=[1, 3, 8])
        t = report(tmp_path, manifest(mol1=mol1), base_rows())
        rows = by_k(t5_prefix_rows(t))
        assert rows[8]["n_attempts"] == 5, (
            "a prefix of 8 reported 8 attempts over a 5-candidate stream")
        assert rows[8]["n_delivered_short_of_k"] is True


# =============================================================================================
# TASK 2 -- T1/T2 recovery is computed at each declared prefix
# =============================================================================================
#: q1 hits on its FIRST attempt; q2 misses first and hits SECOND. So @1 recovers one of two and
#: @2 recovers two of two: the prefix has to bite for these to differ.
def nested_rows():
    return [pred("q1", "m", 0, REF_A),
            pred("q2", "m", 0, WRONG),
            pred("q2", "m", 1, REF_B)]


class TestT2ComputesRecoveryAtEveryDeclaredPrefix:
    def test_three_distinct_recovery_results_are_produced(self, tmp_path):
        man = manifest(budget=2, k_values=[1, 2], scheduled={"m": 2})
        t = report(tmp_path, man, nested_rows())["T2"]
        ks = sorted({r["k"] for r in t["rows"]})
        assert ks == [1, 2], f"T2 declared prefixes [1, 2] and computed at {ks}"

    def test_each_result_is_labelled_with_the_k_it_actually_used(self, tmp_path):
        man = manifest(budget=2, k_values=[1, 2], scheduled={"m": 2})
        t = report(tmp_path, man, nested_rows())["T2"]
        assert "k" in t["columns"], "T2 rows carry no @K label"
        for r in t["rows"]:
            assert r.get("k") in (1, 2)

    def test_the_prefix_actually_truncates_the_stream(self, tmp_path):
        """q2's hit is at attempt index 1. @1 must not see it; @2 must."""
        man = manifest(budget=2, k_values=[1, 2], scheduled={"m": 2})
        t = report(tmp_path, man, nested_rows())["T2"]
        rows = by_k(t["rows"])
        assert rows[1]["hit_direct"] == pytest.approx(0.5), (
            "@1 recovered a hit that is only reachable at attempt index 1")
        assert rows[2]["hit_direct"] == pytest.approx(1.0)

    def test_recovery_is_nested_in_k(self, tmp_path):
        """A hit at K=1 is a hit at K=2. Two separate runs would not guarantee this, which is why
        a prefix must be a slice of one ordered stream."""
        man = manifest(budget=2, k_values=[1, 2], scheduled={"m": 2})
        t = report(tmp_path, man, nested_rows())["T2"]
        rows = by_k(t["rows"])
        ks = sorted(rows)
        for a, b in zip(ks, ks[1:]):
            assert rows[b]["hit_direct"] >= rows[a]["hit_direct"], (
                f"hit@{b} < hit@{a}: recovery fell as the budget grew, so the two K are not "
                "prefixes of one stream")

    def test_t2_stays_one_top_level_table(self, tmp_path):
        man = manifest(budget=2, k_values=[1, 2], scheduled={"m": 2})
        t = report(tmp_path, man, nested_rows())
        # This manifest declares no cases, programmes or mol1, so T3-T5 are not rendered.
        # What matters is that two prefixes did not become two tables.
        assert sorted(t) == ["T0", "T1", "T2"], (
            "the top-level table list changed shape; reviewer files index it by position")
        assert not t["T2"].get("subpanels"), "T2 reports its prefixes as rows, not panels"

    def test_an_undeclared_grid_still_reports_at_the_budget_alone(self, tmp_path):
        """No k_values: one result, at the budget, exactly as before."""
        t = report(tmp_path, manifest(), base_rows())["T2"]
        assert sorted({r["k"] for r in t["rows"]}) == [2]
