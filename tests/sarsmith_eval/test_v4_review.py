"""The eight independent v3-review findings, plus the figure-evidence carry-forward (2026-12-24).

Each test here was written RED, against the v3 tree, and confirmed to fail for the reason the
reviewer gave before anything was changed. They pin the SCIENTIFIC property, not the shape of the
output: where a column name had to change (a label that said @100 over a budget of 2) the
assertion on the underlying rate is preserved, so a rename cannot satisfy the test on its own.

Numbering follows the review:

1. T4 separates chronological eligibility from experimental success -- known, future, improved
   and unsuccessful are four independent counts, improvement needs comparable evidence against a
   prespecified criterion, and an unsettled outcome stays unknown.
2. Reference isolation covers episode and applicable target context, not only parent/goal/paper.
3. Intervention budgets are validated: a redirection score above 100 pp is arithmetically
   impossible, so the candidate counts are rejected rather than the output clamped.
4. Pocket effects are computed from matched predictions; a precomputed pocket summary is refused.
5. Attempt reconciliation is per scheduled cell, so a surplus cannot offset a deficit.
6. Historical metric labels state the actual K.
7. T5 scores real pose evidence through the CLI, with UNSCORED still distinct from FAILED.
8. Figure-derived evidence recorded as prose keeps a downstream evidence-origin field.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.covalentformer_eval.cli import ManifestEvidenceError, ScheduleError, run
from src.covalentformer_eval.interventions.cases import (
    CaseCard, redirection_score, smarts_family,
)
from src.covalentformer_eval.io.predictions import parse_row, write_predictions
from src.covalentformer_eval.molkey import mol_key
from src.covalentformer_eval.references.build import (
    ReferenceMergeError, build_reference_sets,
)

PARENT = "c1ccc(CC(=O)N)cc1"
PARENT_2 = "c1ccc(CC(=O)NCC)cc1"
REF_A = "c1cc(F)c(CC(=O)N)cc1"
REF_B = "N#Cc1ccc(CC(=O)N)cc1"
REF_C = "Clc1ccc(CC(=O)N)cc1"
WRONG = "c1ccc(CC(=O)NC)cc1"
WRONG_2 = "CCOc1ccc(CC(=O)N)cc1"

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def K(s):
    return mol_key(s).key


def pred(q, m, i, smi, *, seed=1, cond="primary", ck="ck", status="ok"):
    return parse_row(dict(query_id=q, method_id=m, seed=seed, attempt_index=i, checkpoint=ck,
                          condition_id=cond, status=status, product_smiles_raw=smi))


def manifest(**over):
    man = {
        "budget": 2,
        "source": "fixture",
        "primary_condition": "primary",
        "scheduled": {"m": 4},
        "queries": {
            "q1": {"parent_smiles": PARENT, "paper_id": "pA", "mode": "B", "split": "test"},
            "q2": {"parent_smiles": PARENT_2, "paper_id": "pB", "mode": "B", "split": "test"},
        },
        "pair_rows": [
            {"paper_id": "pA", "episode_uid": "eA", "parent_key": K(PARENT),
             "product_key": K(REF_A)},
            {"paper_id": "pB", "episode_uid": "eB", "parent_key": K(PARENT_2),
             "product_key": K(REF_B)},
        ],
    }
    man.update(over)
    return man


def report(tmp_path, man, rows, out="out"):
    p = tmp_path / "p.jsonl"
    write_predictions(str(p), rows)
    m = tmp_path / "m.json"
    m.write_text(json.dumps(man))
    run(str(p), str(m), str(tmp_path / out))
    data = json.loads((tmp_path / out / "report.json").read_text())
    return {t["table_id"]: t for t in data["tables"]}


def accounting(tmp_path, out="out"):
    return json.loads((tmp_path / out / "accounting.json").read_text())


def base_rows():
    return [pred("q1", "m", 0, REF_A), pred("q2", "m", 0, REF_B)]


# =============================================================================================
# 1. chronological eligibility is not experimental success
# =============================================================================================
#: One step whose four dated successors cover every outcome the review asks to see separated.
#:
#:   REF_B  published BEFORE the cutoff          -> known
#:   REF_A  published after, measured, better    -> future + improved
#:   WRONG_2 published after, measured, worse    -> future + unsuccessful
#:   REF_C  published after, measured in a DIFFERENT assay -> future + unknown
#:
#: The baseline measurement is the parent's own value in the same assay: without it no fold
#: change is comparable and nothing can be called an improvement.
PROGRAMME_FOUR_WAY = {
    "programme": "mock",
    "method": "m",
    "k": 4,
    "attempts_budget": 4,
    "improvement_criterion": {
        "endpoint": "IC50_nM",
        "direction": "lower_is_better",
        "min_fold_change": 2.0,
        "require_same_assay": True,
        "prespecified_on": "2025-12-01",
    },
    "steps": [{
        "step_id": "s1",
        "parent_smiles": PARENT,
        "as_of": "2026-01-01",
        "baseline_measurement": {"endpoint": "IC50_nM", "value": 100.0, "units": "nM",
                                 "assay_id": "A1"},
        "references": [
            {"smiles": REF_B, "published": "2025-06-01",
             "measurement": {"endpoint": "IC50_nM", "value": 90.0, "units": "nM",
                             "assay_id": "A1"}},
            {"smiles": REF_A, "published": "2026-06-01",
             "measurement": {"endpoint": "IC50_nM", "value": 10.0, "units": "nM",
                             "assay_id": "A1"}},
            {"smiles": WRONG_2, "published": "2026-07-01",
             "measurement": {"endpoint": "IC50_nM", "value": 120.0, "units": "nM",
                             "assay_id": "A1"}},
            {"smiles": REF_C, "published": "2026-08-01",
             "measurement": {"endpoint": "IC50_nM", "value": 3.0, "units": "nM",
                             "assay_id": "A_OTHER"}},
        ],
        "generated": [REF_A, WRONG_2, REF_C, WRONG],
    }],
}


class TestT4SeparatesChronologyFromImprovement:
    def test_four_categories_are_reported_independently(self, tmp_path):
        """known / future / improved / unsuccessful are four counts, not two."""
        t = report(tmp_path, manifest(programmes=[PROGRAMME_FOUR_WAY]), base_rows())["T4"]
        row = t["rows"][0]
        assert row["n_known"] == 1
        assert row["n_future"] == 3, "three successors postdate the cutoff"
        assert row["n_improved"] == 1, "only REF_A clears the prespecified criterion"
        assert row["n_unsuccessful"] == 1, "WRONG_2 was measured and did not improve"
        assert row["n_unknown"] == 1, "REF_C's assay is not comparable; it stays unknown"
        # The partition is exact: nothing is defaulted into an arm to make the sums work.
        assert row["n_improved"] + row["n_unsuccessful"] + row["n_unknown"] == row["n_future"]

    def test_publication_date_alone_never_counts_as_improvement(self, tmp_path):
        """With no prespecified criterion, every future outcome is unknown -- not improved."""
        prog = {k: v for k, v in PROGRAMME_FOUR_WAY.items() if k != "improvement_criterion"}
        t = report(tmp_path, manifest(programmes=[prog]), base_rows())["T4"]
        row = t["rows"][0]
        assert row["n_future"] == 3
        assert row["n_improved"] == 0
        assert row["n_unsuccessful"] == 0
        assert row["n_unknown"] == 3

    def test_an_asserted_improvement_verdict_is_refused(self, tmp_path):
        """A reference cannot carry its own 'successful'/'improvement' verdict."""
        prog = json.loads(json.dumps(PROGRAMME_FOUR_WAY))
        prog["steps"][0]["references"][1]["improvement"] = 0.9
        with pytest.raises(ValueError, match="improvement|successful"):
            report(tmp_path, manifest(programmes=[prog]), base_rows())

    def test_recovery_is_reported_per_category(self, tmp_path):
        """Each category gets its own hit/recall columns; none is a blend of the others."""
        t = report(tmp_path, manifest(programmes=[PROGRAMME_FOUR_WAY]), base_rows())["T4"]
        cols = set(t["columns"])
        for cat in ("known", "future", "improved", "unsuccessful"):
            assert any(c.startswith(f"{cat}_hit_at_") for c in cols), f"no hit column for {cat}"
            assert any(c.startswith(f"{cat}_recall_at_") for c in cols), f"no recall for {cat}"
        assert any("unknown" in c for c in cols), "the unknown count must be visible in T4"


# =============================================================================================
# 2. reference isolation by episode and applicable target context
# =============================================================================================
class TestReferenceIsolationByEpisodeAndTarget:
    def _rows(self, **extra):
        """Two episodes of ONE paper, on ONE parent, under ONE objective."""
        common = dict(paper_id="pA", parent_key=K(PARENT), objective_id="g1")
        return [
            dict(common, episode_uid="e1", product_key=K(REF_A), target_id="T1", **extra),
            dict(common, episode_uid="e2", product_key=K(REF_B), target_id="T1", **extra),
        ]

    def test_two_episodes_of_one_paper_do_not_merge_silently(self):
        with pytest.raises(ReferenceMergeError, match="episode"):
            build_reference_sets(self._rows(), goal_key="objective_id", paper_key="paper_id",
                                 merge_papers=False)

    def test_two_targets_of_one_episode_do_not_merge_silently(self):
        rows = [
            dict(paper_id="pA", parent_key=K(PARENT), objective_id="g1", episode_uid="e1",
                 product_key=K(REF_A), target_id="T1"),
            dict(paper_id="pA", parent_key=K(PARENT), objective_id="g1", episode_uid="e1",
                 product_key=K(REF_B), target_id="T2"),
        ]
        with pytest.raises(ReferenceMergeError, match="target"):
            build_reference_sets(rows, goal_key="objective_id", paper_key="paper_id",
                                 merge_papers=False)

    def test_keying_by_episode_isolates_the_design_problems(self):
        sets = build_reference_sets(self._rows(), goal_key="objective_id", paper_key="paper_id",
                                    episode_key="episode_uid", merge_papers=False)
        assert len(sets) == 2, "one query per episode"
        for rs in sets.values():
            assert len(rs.D) == 1, "each episode keeps only its own product"

    def test_requested_aggregation_is_still_allowed(self):
        """Paper-level aggregation is a legitimate request; it just has to be made."""
        sets = build_reference_sets(self._rows(), goal_key="objective_id", paper_key="paper_id",
                                    allow_merge=("episode",), merge_papers=False)
        assert len(sets) == 1
        rs = next(iter(sets.values()))
        assert rs.D == {K(REF_A), K(REF_B)}
        assert rs.merged_contexts.get("episode") == {"e1", "e2"}

    def test_the_cli_refuses_an_accidental_episode_merge(self, tmp_path):
        """End to end: two episodes of one paper on one parent must not become one query."""
        man = manifest(pair_rows=[
            {"paper_id": "pA", "episode_uid": "e1", "parent_key": K(PARENT),
             "product_key": K(REF_A)},
            {"paper_id": "pA", "episode_uid": "e2", "parent_key": K(PARENT),
             "product_key": K(REF_C)},
            {"paper_id": "pB", "episode_uid": "eB", "parent_key": K(PARENT_2),
             "product_key": K(REF_B)},
        ])
        with pytest.raises(ReferenceMergeError, match="episode"):
            report(tmp_path, man, base_rows())

    def test_the_cli_can_key_by_episode(self, tmp_path):
        """Declared on both sides, the two episodes are scored as two design problems."""
        man = manifest(
            reference_episode_key="episode_uid",
            queries={
                "q1": {"parent_smiles": PARENT, "paper_id": "pA", "episode_uid": "e1",
                       "mode": "B", "split": "test"},
                "q2": {"parent_smiles": PARENT_2, "paper_id": "pB", "episode_uid": "eB",
                       "mode": "B", "split": "test"},
            },
            pair_rows=[
                {"paper_id": "pA", "episode_uid": "e1", "parent_key": K(PARENT),
                 "product_key": K(REF_A)},
                {"paper_id": "pA", "episode_uid": "e2", "parent_key": K(PARENT),
                 "product_key": K(REF_C)},
                {"paper_id": "pB", "episode_uid": "eB", "parent_key": K(PARENT_2),
                 "product_key": K(REF_B)},
            ])
        t0 = report(tmp_path, man, base_rows())["T0"]["rows"]
        row = next(r for r in t0 if r["query_id"] == "q1")
        # REF_A is episode e1's own product and was generated: recall 1.0 against a reference set
        # of ONE. Pooled with e2 the same generation would read as 0.5 -- the model credited with
        # half of a problem it was never asked.
        assert row["recall_D"] == pytest.approx(1.0)

    def test_assert_isolated_catches_a_recorded_episode_merge(self):
        sets = build_reference_sets(self._rows(), goal_key="objective_id", paper_key="paper_id",
                                    merge_papers=None)
        rs = next(iter(sets.values()))
        with pytest.raises(ReferenceMergeError):
            rs.assert_isolated()


# =============================================================================================
# 3. intervention budgets
# =============================================================================================
def _card():
    return CaseCard(
        case_id="c1", parent_smiles=PARENT, objective="stability",
        h_a="block ring oxidation", h_b="reach the polar contact",
        h_bad="add lipophilic bulk", paraphrase_a="block the ring position",
        premise_changed="which liability limits the series",
        family_a=smarts_family("aryl_fluoride", "F on ring", "c[F]"),
        family_b=smarts_family("nitrile", "nitrile", "[C]#[N]"),
        approved_by=["r1", "r2"])


class TestInterventionBudgetsAreValidated:
    def test_more_candidates_than_scheduled_attempts_is_refused(self):
        """4 distinct candidates against a scheduled budget of 2 is not a 200% yield."""
        card = _card()
        with pytest.raises(ValueError, match="budget|attempts"):
            redirection_score([REF_A, REF_C, WRONG, WRONG_2], [REF_B], card, n_attempts=2)

    def test_the_redirection_score_cannot_exceed_one_hundred_pp(self):
        """The arithmetic bound is a property of the score, not a display convention."""
        card = _card()
        out = redirection_score([REF_A, REF_A], [REF_B, REF_B], card, n_attempts=2)
        assert -100.0 <= out["score_pp"] <= 100.0

    def test_the_scheduled_denominator_is_preserved(self):
        """Fewer candidates than scheduled still divide by the schedule."""
        card = _card()
        out = redirection_score([REF_A], [REF_B], card, n_attempts=2)
        assert out["p_a_given_a"] == pytest.approx(0.5)
        assert out["n_attempts_per_condition"] == 2

    def test_the_cli_refuses_an_over_budget_case(self, tmp_path):
        case = {
            "case_id": "c1", "parent_smiles": PARENT, "objective": "stability",
            "h_a": "a", "h_b": "b", "h_bad": "bad", "paraphrase_a": "a'",
            "premise_changed": "which liability",
            "family_a": {"family_id": "aryl_fluoride", "description": "F", "smarts": "c[F]"},
            "family_b": {"family_id": "nitrile", "description": "CN", "smarts": "[C]#[N]"},
            "approved_by": ["r1", "r2"],
            "n_attempts_per_condition": 1,
            "candidates": {"h_a": [REF_A, REF_C], "h_b": [REF_B]},
        }
        with pytest.raises(ValueError, match="budget|attempts"):
            report(tmp_path, manifest(case_scores=[case]), base_rows())


# =============================================================================================
# 4. pocket effects come from matched predictions
# =============================================================================================
POCKET_EXPERIMENT = {
    "budget": 2,
    # v5: the MaxTan prefix K (budget) and the SCHEDULED attempt budget are different numbers and
    # are declared separately; approved_edit is the prespecified directional hypothesis the
    # primary pocket measure is scored against.
    "scheduled_attempts": 2,
    "seeds": 1,
    "queries": [
        {"query_id": "pq1", "parent_smiles": PARENT, "target_id": "T1",
         "sequence": "MKAAAAAAAAAACDEFGHIK", "pocket_experimental": "pq1_exp.pdb",
         "pocket_predicted": "pq1_pred.pdb",
         "approved_edit": {"predicate": "add_halogen", "prespecified_on": "2026-12-24"}},
        {"query_id": "pq2", "parent_smiles": PARENT_2, "target_id": "T2",
         "sequence": "WWWWWWWWWWWWWWWWWWWW", "pocket_experimental": "pq2_exp.pdb",
         "pocket_predicted": "pq2_pred.pdb",
         "approved_edit": {"predicate": "add_hbond_acceptor", "prespecified_on": "2026-12-24"}},
    ],
    "reference_keys": {"pq1": [K(REF_A)], "pq2": [K(REF_B)]},
    "candidates": {
        "pq1::pocket_given": [REF_A, WRONG],
        "pq1::pocket_omitted": [WRONG, WRONG_2],
        "pq1::consensus_geometry": [REF_A, WRONG_2],
        "pq1::counterfactual_pocket": [WRONG, WRONG_2],
        "pq2::pocket_given": [REF_B, WRONG],
        "pq2::pocket_omitted": [WRONG, WRONG_2],
        "pq2::consensus_geometry": [REF_B, WRONG],
        "pq2::counterfactual_pocket": [WRONG_2, WRONG],
    },
}


class TestPocketEffectsAreComputed:
    def test_a_precomputed_pocket_summary_is_refused(self, tmp_path):
        man = manifest(pocket_effects=[{"condition": "pocket_omitted", "n_pairs": 2,
                                        "mean_a": 0.9, "mean_b": 0.1}])
        with pytest.raises(ManifestEvidenceError, match="pocket"):
            report(tmp_path, man, base_rows())

    def test_pocket_effects_are_computed_from_the_arm_predictions(self, tmp_path):
        """v5: the pocket rows moved into the T3b subpanel and MaxTan became SECONDARY.

        The claim under test is unchanged -- every pocket figure is recomputed from the arm
        candidates, never read out of the manifest -- so the assertion is the same measured
        difference, now read from the labelled secondary row where MaxTan lives.
        """
        t = report(tmp_path, manifest(pocket_experiment=POCKET_EXPERIMENT),
                   base_rows())["T3"]
        sub = {s["table_id"]: s for s in t["subpanels"]}
        rows = sub["T3b"]["rows"]
        assert rows, "no pocket rows were produced from the arm evidence"
        omitted = next(r for r in rows
                       if str(r["contrast"]) == "[secondary MaxTan] pocket_omitted")
        # Both queries are paired, and the real pocket recovered the reference while the
        # omitted arm did not: a measured difference, from the candidates.
        assert omitted["matched_queries"] == 2
        assert omitted["appropriate_edits_control"] > omitted["appropriate_edits_arm"]

    def test_the_primary_pocket_measure_is_the_directional_edit_panel(self, tmp_path):
        """v5: MaxTan is demoted. The primary rows are the three directional contrasts."""
        t = report(tmp_path, manifest(pocket_experiment=POCKET_EXPERIMENT),
                   base_rows())["T3"]
        rows = {s["table_id"]: s for s in t["subpanels"]}["T3b"]["rows"]
        primary = [r for r in rows if not str(r["contrast"]).startswith("[secondary")]
        assert {r["contrast"] for r in primary} == {
            "consensus_versus_absent_gain", "alternative_pose_robustness",
            "counterfactual_redirection"}
        # Eligible counts travel with every contrast: an unscoreable query is counted, not dropped.
        for r in primary:
            assert r["n_eligible"] is not None and r["n_ineligible"] is not None

    def test_the_falsification_verdict_is_computed_not_declared(self, tmp_path):
        acct = None
        report(tmp_path, manifest(pocket_experiment=POCKET_EXPERIMENT), base_rows())
        acct = accounting(tmp_path)
        pocket = acct["derived_sections"]["T3b"]
        assert pocket["falsification"]["verdict"] in (
            "not_reading_pocket", "discriminates", "unavailable")
        assert pocket["panel"]["contrasts"], "the computed contrasts must be recorded"
        assert pocket["maxtan_effects_secondary"], (
            "the secondary MaxTan effects must still be recorded")


# =============================================================================================
# 5. per-cell attempt reconciliation
# =============================================================================================
class TestPerCellReconciliation:
    def test_a_surplus_in_one_cell_cannot_offset_a_deficit_in_another(self, tmp_path):
        """Three attempts on q1 and one on q2 total the scheduled four -- and are still wrong."""
        rows = [pred("q1", "m", 0, REF_A), pred("q1", "m", 1, WRONG), pred("q1", "m", 2, WRONG_2),
                pred("q2", "m", 0, REF_B)]
        # attempt_index 2 lies outside q1's per-cell budget of 2. Counted into the method total
        # of 4 it cancels q2's missing slot exactly, and the run reports as complete.
        with pytest.raises(ScheduleError, match="outside their own cell"):
            report(tmp_path, manifest(), rows)

    def test_the_accounting_reports_every_cell(self, tmp_path):
        rows = [pred("q1", "m", 0, REF_A), pred("q1", "m", 1, WRONG),
                pred("q2", "m", 0, REF_B)]
        report(tmp_path, manifest(), rows)
        acct = accounting(tmp_path)
        cells = acct["cell_reconciliation"]["rows"]
        assert len(cells) == 2, "one row per scheduled (query, method, condition, seed) cell"
        by_q = {tuple(c["cell"])[0]: c for c in cells}
        assert by_q["q1"]["missing"] == 0
        assert by_q["q2"]["missing"] == 1
        assert acct["cell_reconciliation"]["all_accounted_for"] is False
        assert "q2" in str(acct["cell_reconciliation"]["cells_with_missing_attempts"])


# =============================================================================================
# 6. metric labels state the actual K
# =============================================================================================
class TestHistoricalLabelsStateK:
    def test_a_budget_of_two_is_not_labelled_at_100(self, tmp_path):
        prog = dict(PROGRAMME_FOUR_WAY, k=2, attempts_budget=2)
        prog["steps"] = json.loads(json.dumps(PROGRAMME_FOUR_WAY["steps"]))
        prog["steps"][0]["generated"] = [REF_A, WRONG_2]
        t = report(tmp_path, manifest(programmes=[prog]), base_rows())["T4"]
        assert not any("at_100" in c for c in t["columns"]), t["columns"]
        assert "known_hit_at_2" in t["columns"]
        assert t["rows"][0]["k"] == 2

    def test_several_prefix_budgets_are_supported(self, tmp_path):
        prog = json.loads(json.dumps(PROGRAMME_FOUR_WAY))
        prog.pop("k", None)
        prog["k_values"] = [1, 4]
        t = report(tmp_path, manifest(programmes=[prog]), base_rows())["T4"]
        ks = sorted(r["k"] for r in t["rows"])
        assert ks == [1, 4], "one row per requested prefix budget"

    def test_a_prefix_budget_above_the_schedule_is_refused(self, tmp_path):
        prog = dict(PROGRAMME_FOUR_WAY, k=100, attempts_budget=4)
        with pytest.raises(ValueError, match="budget|prefix|scheduled"):
            report(tmp_path, manifest(programmes=[prog]), base_rows())


# =============================================================================================
# 7. T5 consumes real pose evidence through the CLI
# =============================================================================================
def _pose(name):
    meta = json.loads((FIXTURES / "poses.json").read_text())
    p = meta["poses"][name]
    return {"smiles": p["smiles"],
            "molblock": (FIXTURES / p["molblock_file"]).read_text(),
            "anchor_sg_xyz": p["anchor_sg_xyz"]}


def mol1_with_poses():
    pre, bonded, wide = _pose("pose_prereaction"), _pose("pose_bonded"), _pose("pose_wide")
    return {
        "programme_card": "ZAP70",
        "parent_smiles": "C=CC(=O)Nc1ccccc1",
        "split": {"leakage_checked": True, "allows_one_leg_pairs": False},
        "methods": [
            {"method": "m_posed",
             "candidates": [
                 dict(pre, candidate_id="pre"),
                 dict(bonded, candidate_id="bonded", bond_declared=True),
                 dict(wide, candidate_id="wide"),
                 {"smiles": "C=CC(=O)Nc1ccc(C#N)cc1", "candidate_id": "no_pose"},
             ],
             "blinded_examples": 2},
        ],
    }


class TestT5GeometryThroughTheCli:
    def test_c3_and_c4_are_actually_scored(self, tmp_path):
        t = report(tmp_path, manifest(mol1=mol1_with_poses()), base_rows())["T5"]
        row = t["rows"][0]
        assert row["c3"] is not None, "C3 is unscoreable through the CLI: poses never arrive"
        assert row["c4"] is not None, "C4 is unscoreable through the CLI: poses never arrive"

    def test_an_imposed_bond_is_unscored_not_passed(self, tmp_path):
        report(tmp_path, manifest(mol1=mol1_with_poses()), base_rows())
        detail = accounting(tmp_path)["derived_sections"]["T5"][0]["cascade"]
        assert detail["n_unscored_imposed_bond"] >= 1
        assert detail["n_unscored_no_pose"] >= 1, "the pose-less candidate must stay UNSCORED"

    def test_a_failed_geometry_is_distinct_from_an_unscored_one(self, tmp_path):
        report(tmp_path, manifest(mol1=mol1_with_poses()), base_rows())
        detail = accounting(tmp_path)["derived_sections"]["T5"][0]["cascade"]
        assert detail["n_fail_C3"] >= 1, "the 6 A pose is a measured failure, not an absence"
        assert detail["n_pass_C3"] >= 1
        assert detail["n_pass_C4"] >= 1, "the 107 deg pre-reaction pose must pass C4"


# =============================================================================================
# 8. figure-derived evidence keeps its origin downstream
# =============================================================================================
class TestEvidenceOrigin:
    def test_a_figure_reference_recorded_as_prose_is_recoverable(self):
        from src.covalentformer_eval.adapters.evidence_origin import derive_evidence_origin
        row = {"pair_uid": "p1", "pair_source": "prose",
               "table_ref": "Figure 3C, rows for 7 and 17"}
        out = derive_evidence_origin(row)
        assert out["evidence_origin"] == "figure"
        assert out["pair_source"] == "prose", "the frozen extraction field is never rewritten"
        assert "Figure 3C" in out["evidence_origin_basis"]

    def test_table_and_prose_are_unchanged(self):
        from src.covalentformer_eval.adapters.evidence_origin import derive_evidence_origin
        assert derive_evidence_origin(
            {"pair_source": "table", "table_ref": "Table 4, rows 39 and 44"}
        )["evidence_origin"] == "table"
        assert derive_evidence_origin(
            {"pair_source": "prose", "table_ref": None}
        )["evidence_origin"] == "prose"

    def test_a_mixed_reference_is_not_collapsed(self):
        from src.covalentformer_eval.adapters.evidence_origin import derive_evidence_origin
        out = derive_evidence_origin(
            {"pair_source": "prose",
             "table_ref": "Table 1, compound 4, and Figure 2B, compound 3"})
        assert out["evidence_origin"] == "figure_and_table"
