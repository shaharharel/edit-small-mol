"""Regression tests for the seven v2 evaluation corrections (2026-12-24).

These sit alongside the independent reviewer's file and are deliberately NOT the same tests. The
reviewer's assertions pin the observable outcome on one fixture; these pin the *mechanism* on
inputs built here, so a refactor cannot satisfy the reviewer's numbers by accident while losing
the property behind them. Each section names the scientific error it exists to prevent.

Every path is built with ``tmp_path`` or located from the package root. Nothing here depends on
the directory pytest was started from, and no absolute machine path appears.
"""
from __future__ import annotations

import json

import pytest

from src.covalentformer_eval.cli import (
    CliError, ManifestEvidenceError, ScheduleError, run,
)
from src.covalentformer_eval.interventions.cases import (
    CaseCard, redirection_score, smarts_family,
)
from src.covalentformer_eval.io.predictions import (
    MixedCheckpointError, assert_single_checkpoint, assert_unique_attempts, parse_row, reconcile,
    write_predictions,
)
from src.covalentformer_eval.molkey import mol_key
from src.covalentformer_eval.references.build import (
    ReferenceMergeError, build_reference_sets,
)

PARENT = "c1ccc(CC(=O)N)cc1"
PARENT_2 = "c1ccc(CC(=O)NCC)cc1"
REF_A = "c1cc(F)c(CC(=O)N)cc1"
REF_B = "N#Cc1ccc(CC(=O)N)cc1"
WRONG = "c1ccc(CC(=O)NC)cc1"
WRONG_2 = "CCOc1ccc(CC(=O)N)cc1"


def K(s):
    return mol_key(s).key


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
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
    return {t["table_id"]: t["rows"] for t in data["tables"]}


def accounting(tmp_path, out="out"):
    return json.loads((tmp_path / out / "accounting.json").read_text())


# ---------------------------------------------------------------------------------------------
# 1. the denominator is the schedule
# ---------------------------------------------------------------------------------------------
class TestScheduledPopulation:
    """A query a method produced NOTHING for must not vanish from its own denominator.

    This is the error that makes a weak method look perfect: score only what came back and two of
    two becomes one of one, so 50% prints as 100% with no missing data and no warning.
    """

    def test_a_dropped_query_is_scored_as_a_real_zero(self, tmp_path):
        tables = report(tmp_path, manifest(), [pred("q1", "m", 0, REF_A)])
        row = next(r for r in tables["T2"] if r["method"] == "m")
        assert (row["n"], row["hit_direct"]) == (2, 0.5)
        assert row["n_missing"] == 1

    def test_the_missing_cell_is_labelled_in_the_audit_trail(self, tmp_path):
        tables = report(tmp_path, manifest(), [pred("q1", "m", 0, REF_A)])
        by_q = {r["query_id"]: r for r in tables["T0"] if r["method"] == "m"}
        assert by_q["q1"]["status"] == "scored"
        assert by_q["q2"]["status"] == "missing"
        # A real zero, not an NA: it must print 0, not '--'.
        assert by_q["q2"]["hit_D"] == 0

    def test_a_missing_cell_keeps_the_scheduled_budget_as_its_denominator(self, tmp_path):
        tables = report(tmp_path, manifest(), [pred("q1", "m", 0, REF_A)])
        q2 = next(r for r in tables["T0"] if r["query_id"] == "q2")
        assert q2["n_attempts"] == 2, "budget, not the zero attempts that came back"

    def test_unsupported_is_held_out_of_the_denominator(self, tmp_path):
        """A task a method CANNOT express is not a miss."""
        man = manifest(unsupported=[{"method_id": "m", "query_id": "q2",
                                     "reason": "no objective channel for mode B"}])
        tables = report(tmp_path, man, [pred("q1", "m", 0, REF_A)])
        row = next(r for r in tables["T2"] if r["method"] == "m")
        assert (row["n"], row["hit_direct"]) == (1, 1.0)
        assert (row["n_unsupported"], row["n_missing"]) == (1, 0)

    def test_unsupported_and_missing_are_different_rows_not_one_convention(self, tmp_path):
        """The same absence, scored two ways, must not be reachable by accident."""
        rows = [pred("q1", "m", 0, REF_A)]
        plain = report(tmp_path, manifest(), rows, out="plain")
        held = report(tmp_path,
                      manifest(unsupported=[{"method_id": "m", "query_id": "q2",
                                             "reason": "cannot express"}]),
                      rows, out="held")
        assert next(r for r in plain["T2"] if r["method"] == "m")["hit_direct"] == 0.5
        assert next(r for r in held["T2"] if r["method"] == "m")["hit_direct"] == 1.0

    def test_unsupported_must_carry_a_reason(self, tmp_path):
        man = manifest(unsupported=[{"method_id": "m", "query_id": "q2"}])
        with pytest.raises(ManifestEvidenceError, match="reason"):
            report(tmp_path, man, [pred("q1", "m", 0, REF_A)])

    def test_a_method_cannot_answer_a_task_it_declared_unsupported(self, tmp_path):
        man = manifest(unsupported=[{"method_id": "m", "query_id": "q2", "reason": "cannot"}])
        with pytest.raises(ManifestEvidenceError, match="unsupported"):
            report(tmp_path, man, [pred("q1", "m", 0, REF_A), pred("q2", "m", 0, REF_B)])

    def test_an_explicit_schedule_keeps_a_wholly_absent_arm_in_the_population(self, tmp_path):
        """The translation cannot infer a condition nobody ran; an explicit cell can."""
        man = manifest(schedule=[
            {"query_id": "q1", "method_id": "m", "condition_id": "primary", "seed": 1},
            {"query_id": "q2", "method_id": "m", "condition_id": "primary", "seed": 1},
        ])
        tables = report(tmp_path, man, [pred("q1", "m", 0, REF_A)])
        assert next(r for r in tables["T2"] if r["method"] == "m")["n"] == 2

    def test_predictions_outside_an_explicit_schedule_are_refused(self, tmp_path):
        man = manifest(schedule=[
            {"query_id": "q1", "method_id": "m", "condition_id": "primary", "seed": 1},
        ])
        with pytest.raises(ScheduleError, match="never scheduled"):
            report(tmp_path, man, [pred("q1", "m", 0, REF_A), pred("q2", "m", 0, REF_B)])

    def test_a_schedule_cell_must_name_all_four_axes(self, tmp_path):
        man = manifest(schedule=[{"query_id": "q1", "method_id": "m", "seed": 1}])
        with pytest.raises(ScheduleError, match="condition_id"):
            report(tmp_path, man, [pred("q1", "m", 0, REF_A)])

    def test_the_scored_population_is_reported_in_the_accounting(self, tmp_path):
        report(tmp_path, manifest(), [pred("q1", "m", 0, REF_A)])
        pop = accounting(tmp_path)["scored_population"]
        assert pop["scheduled_cells"] == 2
        assert pop["missing_scored_zero"] == 1


# ---------------------------------------------------------------------------------------------
# 2. interventions are never pooled into primary results
# ---------------------------------------------------------------------------------------------
class TestGroupingAxes:
    """Mode, split, condition, checkpoint and seed each change what a number means."""

    def test_an_intervention_arm_does_not_touch_the_primary_row(self, tmp_path):
        rows = [pred("q1", "m", 0, REF_A), pred("q2", "m", 0, REF_B),
                pred("q1", "m", 0, PARENT, cond="swap"),
                pred("q2", "m", 0, PARENT_2, cond="swap")]
        tables = report(tmp_path, manifest(), rows)
        primary = [r for r in tables["T2"] if r["condition"] == "primary"]
        assert len(primary) == 1
        assert primary[0]["hit_direct"] == 1.0, "the swap arm's zeros must not drag this down"

    def test_the_intervention_row_survives_and_is_labelled(self, tmp_path):
        rows = [pred("q1", "m", 0, REF_A), pred("q2", "m", 0, REF_B),
                pred("q1", "m", 0, PARENT, cond="swap"),
                pred("q2", "m", 0, PARENT_2, cond="swap")]
        tables = report(tmp_path, manifest(), rows)
        classes = {r["condition"]: r["result_class"] for r in tables["T2"]}
        assert classes == {"primary": "primary", "swap": "intervention"}

    def test_modes_and_splits_are_not_averaged_together(self, tmp_path):
        man = manifest()
        man["queries"]["q2"].update(mode="A", split="dev")
        tables = report(tmp_path, man, [pred("q1", "m", 0, REF_A), pred("q2", "m", 0, REF_B)])
        assert {(r["mode"], r["split"]) for r in tables["T2"]} == {("B", "test"), ("A", "dev")}

    def test_two_seeds_are_two_rows_by_default(self, tmp_path):
        rows = [pred("q1", "m", 0, REF_A, seed=1), pred("q2", "m", 0, REF_B, seed=1),
                pred("q1", "m", 0, WRONG, seed=2), pred("q2", "m", 0, WRONG_2, seed=2)]
        tables = report(tmp_path, manifest(), rows)
        seeds = sorted(str(r["seed"]) for r in tables["T2"])
        assert seeds == ["1", "2"]
        assert {r["hit_direct"] for r in tables["T2"]} == {1.0, 0.0}

    def test_seeds_are_pooled_only_when_asked(self, tmp_path):
        rows = [pred("q1", "m", 0, REF_A, seed=1), pred("q2", "m", 0, REF_B, seed=1),
                pred("q1", "m", 0, WRONG, seed=2), pred("q2", "m", 0, WRONG_2, seed=2)]
        tables = report(tmp_path, manifest(seed_aggregation="pooled"), rows)
        assert len(tables["T2"]) == 1
        assert str(tables["T2"][0]["seed"]) == "1,2"

    def test_an_unknown_seed_aggregation_is_refused(self, tmp_path):
        with pytest.raises(CliError, match="seed_aggregation"):
            report(tmp_path, manifest(seed_aggregation="average"), [pred("q1", "m", 0, REF_A)])

    def test_t1_is_grouped_on_the_same_axes_as_t2(self, tmp_path):
        rows = [pred("q1", "m", 0, REF_A), pred("q2", "m", 0, REF_B),
                pred("q1", "m", 0, PARENT, cond="swap"),
                pred("q2", "m", 0, PARENT_2, cond="swap")]
        tables = report(tmp_path, manifest(), rows)
        assert {r["condition"] for r in tables["T1"]} == {"primary", "swap"}


# ---------------------------------------------------------------------------------------------
# 3. reference isolation
# ---------------------------------------------------------------------------------------------
class TestReferenceIsolation:
    """Another paper's product must never enlarge the set a query is scored against."""

    def test_a_second_paper_does_not_widen_the_direct_set(self, tmp_path):
        man = manifest()
        man["pair_rows"].append({"paper_id": "other", "episode_uid": "other_e",
                                 "parent_key": K(PARENT), "product_key": K(WRONG_2)})
        tables = report(tmp_path, man, [pred("q1", "m", 0, REF_A), pred("q2", "m", 0, REF_B)])
        q1 = next(r for r in tables["T0"] if r["query_id"] == "q1")
        assert q1["hit_D"] == 1
        t2 = next(r for r in tables["T2"] if r["condition"] == "primary")
        assert t2["recall_direct"] == 1.0, "recall must not be diluted by another paper's product"

    def test_merging_without_being_asked_raises(self):
        rows = [{"paper_id": "pX", "episode_uid": "eX", "parent_key": K(PARENT),
                 "product_key": K(REF_A)},
                {"paper_id": "pY", "episode_uid": "eY", "parent_key": K(PARENT),
                 "product_key": K(REF_B)}]
        with pytest.raises(ReferenceMergeError, match="separate design problem"):
            build_reference_sets(rows, merge_papers=False)

    def test_requested_aggregation_is_still_allowed(self):
        rows = [{"paper_id": "pX", "episode_uid": "eX", "parent_key": K(PARENT),
                 "product_key": K(REF_A)},
                {"paper_id": "pY", "episode_uid": "eY", "parent_key": K(PARENT),
                 "product_key": K(REF_B)}]
        sets = build_reference_sets(rows, merge_papers=True)
        rs = next(iter(sets.values()))
        assert rs.D == {K(REF_A), K(REF_B)}
        assert rs.merged_papers == {"pX", "pY"}, "a deliberate merge is still recorded"

    def test_assert_isolated_refuses_a_pooled_set(self):
        rows = [{"paper_id": "pX", "episode_uid": "eX", "parent_key": K(PARENT),
                 "product_key": K(REF_A)},
                {"paper_id": "pY", "episode_uid": "eY", "parent_key": K(PARENT),
                 "product_key": K(REF_B)}]
        rs = next(iter(build_reference_sets(rows, merge_papers=True).values()))
        with pytest.raises(ReferenceMergeError):
            rs.assert_isolated()

    def test_an_isolated_set_passes_the_assertion(self):
        rows = [{"paper_id": "pX", "episode_uid": "eX", "parent_key": K(PARENT),
                 "product_key": K(REF_A)}]
        rs = next(iter(build_reference_sets(rows, paper_key="paper_id").values()))
        rs.assert_isolated()           # must not raise

    def test_a_mislabelled_paper_is_an_error_not_an_empty_reference_set(self, tmp_path):
        """A broken join must not print as 'this query has no references'."""
        man = manifest()
        man["queries"]["q1"]["paper_id"] = "typo"
        with pytest.raises(CliError, match="mislabelled"):
            report(tmp_path, man, [pred("q1", "m", 0, REF_A), pred("q2", "m", 0, REF_B)])


# ---------------------------------------------------------------------------------------------
# 4. one prediction file, one checkpoint
# ---------------------------------------------------------------------------------------------
class TestCheckpointContract:
    def test_a_mixed_stream_is_refused_by_the_cli(self, tmp_path):
        rows = [pred("q1", "m", 0, REF_A, ck="ck1"), pred("q2", "m", 0, REF_B, ck="ck2")]
        with pytest.raises(ValueError):
            report(tmp_path, manifest(), rows)

    def test_the_refusal_is_both_contract_error_and_value_error(self):
        rows = [pred("q1", "m", 0, REF_A, ck="ck1"), pred("q1", "m", 1, REF_B, ck="ck2")]
        with pytest.raises(MixedCheckpointError):
            assert_single_checkpoint(rows)
        with pytest.raises(ValueError):
            assert_single_checkpoint(rows)

    def test_the_duplicate_attempt_check_cannot_catch_it(self):
        """Why the separate check exists: attempt_uid INCLUDES the checkpoint.

        Two checkpoints answering the same attempt_index are two distinct uids, so the uniqueness
        assertion passes precisely because the stream is mixed.
        """
        rows = [pred("q1", "m", 0, REF_A, ck="ck1"), pred("q1", "m", 0, REF_B, ck="ck2")]
        assert_unique_attempts(rows)                     # passes, which is the problem
        with pytest.raises(MixedCheckpointError):
            assert_single_checkpoint(rows)

    def test_a_single_checkpoint_is_returned_and_reported(self, tmp_path):
        report(tmp_path, manifest(), [pred("q1", "m", 0, REF_A, ck="ck9")])
        assert accounting(tmp_path)["checkpoint"] == "ck9"

    def test_an_empty_stream_has_no_checkpoint_rather_than_a_guess(self):
        assert assert_single_checkpoint([]) is None

    def test_the_checkpoint_travels_onto_every_result_row(self, tmp_path):
        tables = report(tmp_path, manifest(), [pred("q1", "m", 0, REF_A, ck="ck9")])
        assert {r["checkpoint"] for r in tables["T0"]} == {"ck9"}
        assert {r["checkpoint"] for r in tables["T2"]} == {"ck9"}


# ---------------------------------------------------------------------------------------------
# 5. T1 is an aggregate of T0, not a second measurement
# ---------------------------------------------------------------------------------------------
class TestT1DerivesFromT0:
    def _rows(self):
        return [pred("q1", "m", 0, REF_A), pred("q1", "m", 1, REF_A),
                pred("q2", "m", 0, REF_B), pred("q2", "m", 1, WRONG)]

    def test_uniqueness_is_the_mean_of_the_per_query_values(self, tmp_path):
        tables = report(tmp_path, manifest(), self._rows())
        per_query = [r["uniqueness"] for r in tables["T0"] if r["method"] == "m"]
        assert all(v is not None for v in per_query)
        agg = next(r for r in tables["T1"] if r["method"] == "m")["uniqueness"]
        assert agg == pytest.approx(sum(per_query) / len(per_query))

    def test_uniqueness_is_not_silently_recomputed_from_scratch(self, tmp_path):
        """q1 repeats its only candidate (0.5), q2 gives two distinct ones (1.0): mean 0.75.

        A recomputation over the pooled candidate pool would give 3/4 by coincidence here, so the
        per-query values are asserted too -- the mean must come from THEM.
        """
        tables = report(tmp_path, manifest(), self._rows())
        per_query = {r["query_id"]: r["uniqueness"] for r in tables["T0"] if r["method"] == "m"}
        assert per_query["q1"] == pytest.approx(0.5)
        assert per_query["q2"] == pytest.approx(1.0)
        assert next(r for r in tables["T1"] if r["method"] == "m")["uniqueness"] == \
            pytest.approx(0.75)

    def test_training_novelty_propagates_when_a_training_set_is_supplied(self, tmp_path):
        man = manifest(training_keys=[K(REF_A)])
        tables = report(tmp_path, man, self._rows())
        per_query = [r for r in tables["T0"] if r["method"] == "m"]
        assert all(r["uniqueness"] is not None for r in per_query)
        agg = next(r for r in tables["T1"] if r["method"] == "m")
        assert agg["novelty"] is not None and agg["novelty"] < 1.0

    def test_novelty_is_unavailable_not_zero_without_a_training_set(self, tmp_path):
        tables = report(tmp_path, manifest(), self._rows())
        assert next(r for r in tables["T1"] if r["method"] == "m")["novelty"] is None

    def test_parent_distance_reaches_t1_instead_of_rendering_as_na(self, tmp_path):
        tables = report(tmp_path, manifest(), self._rows())
        cell = next(r for r in tables["T1"]
                    if r["method"] == "m")["median_parent_distance_iqr"]
        assert cell != "--", "the column was hardcoded None and always printed '--'"

    def test_an_unsupported_cell_is_excluded_from_the_t1_denominator(self, tmp_path):
        man = manifest(unsupported=[{"method_id": "m", "query_id": "q2", "reason": "cannot"}])
        tables = report(tmp_path, man, [pred("q1", "m", 0, REF_A)])
        agg = next(r for r in tables["T1"] if r["method"] == "m")
        assert agg["n_queries"] == 1
        assert agg["attempts"] == 2, "budget x counted queries, not x scheduled cells"


# ---------------------------------------------------------------------------------------------
# 6. the manifest supplies evidence, never a result
# ---------------------------------------------------------------------------------------------
CASE_EVIDENCE = {
    "case_id": "c1",
    "parent_smiles": PARENT,
    "objective": "stability",
    "h_a": "block ring oxidation",
    "h_b": "reach the polar contact",
    "h_bad": "add lipophilic bulk",
    "paraphrase_a": "the ring position should be blocked",
    "premise_changed": "which liability limits the series",
    "family_a": {"family_id": "aryl_fluoride", "description": "F on ring", "smarts": "c[F]"},
    "family_b": {"family_id": "nitrile", "description": "nitrile", "smarts": "[C]#[N]"},
    "approved_by": ["r1", "r2"],
    "n_attempts_per_condition": 2,
    "candidates": {"h_a": [REF_A], "h_b": [REF_B], "paraphrase_a": [REF_A], "h_bad": [WRONG]},
    "explicit_challenges": 1,
    "plan_quality": None,
}

#: Updated 2026-12-24 for v3-review finding 1. This fixture used to carry
#: ``{"smiles": REF_A, "published": "2026-06-01", "improvement": 0.8}``: a successor asserting its
#: own outcome, which is now refused, and a later publication date that T4 rendered under the
#: heading "improved". Chronology and experiment are separate here, so the mechanism this file
#: exists to pin is the separation itself, not the two-arm shape that hid it.
PROGRAMME_EVIDENCE = {
    "programme": "mock",
    "method": "m",
    "k": 2,
    "attempts_budget": 2,
    "improvement_criterion": {"endpoint": "IC50_nM", "direction": "lower_is_better",
                              "min_fold_change": 2.0, "require_same_assay": True,
                              "prespecified_on": "2025-12-01"},
    "steps": [{"step_id": "s1", "parent_smiles": PARENT, "as_of": "2026-01-01",
               "baseline_measurement": {"endpoint": "IC50_nM", "value": 100.0, "units": "nM",
                                        "assay_id": "A1"},
               "references": [
                   {"smiles": REF_A, "published": "2026-06-01",
                    "measurement": {"endpoint": "IC50_nM", "value": 10.0, "units": "nM",
                                    "assay_id": "A1"}},
                   {"smiles": REF_B, "published": "2025-06-01"}],
               "generated": [REF_A, WRONG]}],
}

MOL1_EVIDENCE = {
    "programme_card": "ZAP70",
    "parent_smiles": "C=CC(=O)Nc1ccccc1",
    "split": {"leakage_checked": True, "allows_one_leg_pairs": False},
    "methods": [{"method": "m", "candidates": ["C=CC(=O)Nc1ccc(F)cc1", "CC(=O)Nc1ccccc1"],
                 "blinded_examples": 2}],
}


class TestManifestCannotSupplyResults:
    def _rows(self):
        return [pred("q1", "m", 0, REF_A), pred("q2", "m", 0, REF_B)]

    def test_a_case_score_in_the_manifest_is_refused(self, tmp_path):
        man = manifest(case_scores=[dict(CASE_EVIDENCE, score_pp=97.0)])
        with pytest.raises(ValueError, match="derived result field"):
            report(tmp_path, man, self._rows())

    @pytest.mark.parametrize("field", ["score", "p_a_given_a", "drift", "redirection_pp"])
    def test_every_derived_case_field_is_refused(self, tmp_path, field):
        man = manifest(case_scores=[dict(CASE_EVIDENCE, **{field: 1.0})])
        with pytest.raises(ValueError, match="derived result field"):
            report(tmp_path, man, self._rows())

    def test_t3_is_recomputed_from_the_candidates(self, tmp_path):
        """The reported redirection must equal the scoring function on the same evidence."""
        tables = report(tmp_path, manifest(case_scores=[CASE_EVIDENCE]), self._rows())
        card = CaseCard(
            case_id="c1", parent_smiles=PARENT, objective="stability",
            h_a=CASE_EVIDENCE["h_a"], h_b=CASE_EVIDENCE["h_b"], h_bad=CASE_EVIDENCE["h_bad"],
            paraphrase_a=CASE_EVIDENCE["paraphrase_a"],
            premise_changed=CASE_EVIDENCE["premise_changed"],
            family_a=smarts_family("aryl_fluoride", "F on ring", "c[F]"),
            family_b=smarts_family("nitrile", "nitrile", "[C]#[N]"),
            approved_by=["r1", "r2"])
        expected = redirection_score([REF_A], [REF_B], card, n_attempts=2)["score_pp"]
        row = next(r for r in tables["T3"] if r["case_group"] == "c1")
        assert row["redirection_pp"] == pytest.approx(expected)

    def test_a_case_without_candidates_cannot_be_scored(self, tmp_path):
        man = manifest(case_scores=[{k: v for k, v in CASE_EVIDENCE.items()
                                     if k != "candidates"}])
        with pytest.raises(ManifestEvidenceError, match="candidates"):
            report(tmp_path, man, self._rows())

    def test_a_case_without_a_denominator_cannot_be_scored(self, tmp_path):
        man = manifest(case_scores=[{k: v for k, v in CASE_EVIDENCE.items()
                                     if k != "n_attempts_per_condition"}])
        with pytest.raises(ManifestEvidenceError, match="DENOMINATOR"):
            report(tmp_path, man, self._rows())

    def test_non_discriminating_families_are_refused(self, tmp_path):
        """A family that already matches the parent cannot show redirection."""
        man = manifest(case_scores=[dict(
            CASE_EVIDENCE,
            family_a={"family_id": "amide", "description": "the parent's own amide",
                      "smarts": "C(=O)N"})])
        with pytest.raises(ManifestEvidenceError, match="discriminate"):
            report(tmp_path, man, self._rows())

    @pytest.mark.parametrize("field", ["known_recall", "improved_hits", "evidence_coverage"])
    def test_a_programme_result_in_the_manifest_is_refused(self, tmp_path, field):
        man = manifest(programmes=[dict(PROGRAMME_EVIDENCE, **{field: 1.0})])
        with pytest.raises(ValueError, match="derived result field"):
            report(tmp_path, man, self._rows())

    def test_t4_separates_the_prospective_and_retrospective_arms(self, tmp_path):
        tables = report(tmp_path, manifest(programmes=[PROGRAMME_EVIDENCE]), self._rows())
        row = tables["T4"][0]
        assert row["n_known"] == 1 and row["n_future"] == 1
        # REF_A was published after the cutoff and was generated: a future hit.
        assert row["future_hit_at_2"].startswith("1.000")
        # REF_B predates the cutoff and was NOT generated: known miss, never pooled in.
        assert row["known_hit_at_2"].startswith("0.000")

    def test_t4_does_not_call_a_later_compound_improved_without_evidence(self, tmp_path):
        """Chronology and experiment are separate columns (v3 review, finding 1)."""
        prog = json.loads(json.dumps(PROGRAMME_EVIDENCE))
        # Same dates, same generation -- only the comparable evidence is removed.
        prog["steps"][0]["references"][0].pop("measurement")
        tables = report(tmp_path, manifest(programmes=[prog]), self._rows(), out="out2")
        row = tables["T4"][0]
        assert row["n_future"] == 1, "the date has not changed"
        assert row["n_improved"] == 0, "with no measurement nothing is an improvement"
        assert row["n_unknown"] == 1, "and the outcome stays unknown, not unsuccessful"

    @pytest.mark.parametrize("field", ["c1", "c4", "distinct_c4", "unscored"])
    def test_a_mol1_result_in_the_manifest_is_refused(self, tmp_path, field):
        man = manifest(mol1=dict(
            MOL1_EVIDENCE,
            methods=[dict(MOL1_EVIDENCE["methods"][0], **{field: 1.0})]))
        with pytest.raises(ValueError, match="derived result field"):
            report(tmp_path, man, self._rows())

    def test_a_bare_mol1_summary_list_is_refused(self, tmp_path):
        man = manifest(mol1=[{"method": "m", "attempts": 5, "c1": 1.0}])
        with pytest.raises(ManifestEvidenceError, match="evidence"):
            report(tmp_path, man, self._rows())

    def test_mol1_refuses_an_undeclared_split(self, tmp_path):
        man = manifest(mol1=dict(MOL1_EVIDENCE, split={}))
        with pytest.raises(ValueError, match="leakage_checked"):
            report(tmp_path, man, self._rows())

    def test_t5_scores_the_cascade_and_leaves_geometry_unscored(self, tmp_path):
        tables = report(tmp_path, manifest(mol1=MOL1_EVIDENCE), self._rows())
        row = tables["T5"][0]
        assert row["c1"] == pytest.approx(1.0), "both candidates parse and are not the parent"
        assert row["c2"] == pytest.approx(0.5), "one retains the acrylamide warhead, one does not"
        assert row["c3"] is None and row["c4"] is None, "no pose: unscored, never failed"
        assert row["unscored"] >= 1


# ---------------------------------------------------------------------------------------------
# 7. all five tables run end to end
# ---------------------------------------------------------------------------------------------
class TestEndToEndTables:
    def test_every_table_is_produced_when_its_evidence_is_present(self, tmp_path):
        man = manifest(case_scores=[CASE_EVIDENCE], programmes=[PROGRAMME_EVIDENCE],
                       mol1=MOL1_EVIDENCE)
        tables = report(tmp_path, man, [pred("q1", "m", 0, REF_A), pred("q2", "m", 0, REF_B)])
        assert sorted(tables) == ["T0", "T1", "T2", "T3", "T4", "T5"]

    def test_the_committed_dry_run_exercises_all_of_them(self, dry_run_dir):
        data = json.loads((dry_run_dir / "report.json").read_text())
        assert [t["table_id"] for t in data["tables"]] == ["T0", "T1", "T2", "T3", "T4", "T5"]

    def test_every_dry_run_table_is_stamped_as_a_fixture(self, dry_run_dir):
        data = json.loads((dry_run_dir / "report.json").read_text())
        assert {t["source"] for t in data["tables"]} == {"fixture"}


# ---------------------------------------------------------------------------------------------
# reconciliation: the out-of-range count had been swallowed by a botched edit
# ---------------------------------------------------------------------------------------------
class TestReconciliationReporting:
    def test_out_of_range_attempts_are_reported(self):
        rows = [pred("q1", "m", 0, REF_A), pred("q1", "m", 99, REF_B)]
        row = next(r for r in reconcile(rows, {"m": 2})["rows"] if r["group"] == "m")
        assert row["out_of_range"] == 1
        assert row["returned"] == 1, "an out-of-range index is not a delivery"

    def test_n_queries_touched_counts_queries(self):
        rows = [pred("q1", "m", 0, REF_A), pred("q2", "m", 0, REF_B)]
        row = next(r for r in reconcile(rows, {"m": 4})["rows"] if r["group"] == "m")
        assert row["n_queries_touched"] == 2
