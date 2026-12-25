"""The v4-review findings (2026-12-24), each written RED against the v4 tree first.

The independent reviewer delivered five failing cases in four test functions. Their exact v4
failures, recorded before any source changed:

  uncertain_is_not_a_definite_outcome[relation ">"]  assert (1, 1, 1) == (0, 1, 2)
  uncertain_is_not_a_definite_outcome[value NaN]     assert (0, 2, 1) == (0, 1, 2)
  uncertain_is_not_a_definite_outcome[value Inf]     assert (0, 2, 1) == (0, 1, 2)
  incompatible_pose_cannot_earn_credit               assert 1 == 0
  duplicate_encoding_is_one_proposal                 assert 2 == 1

and ``test_positive_controls`` passed in v4 and must keep passing: it pins behaviour the reviewer
certified as already correct.

The four requirements behind them, and the two larger items delivered with them, are pinned here on
the SCIENTIFIC property rather than on column names, so no rename can satisfy a test by itself:

1. Censoring relations are preserved through improvement scoring. Improvement is awarded only
   where the bound establishes it; otherwise unknown.
2. Non-finite measurements never become a definite outcome.
3. Molecular identity is verified between candidate SMILES and supplied pose before any geometric
   scoring, allowing the approved adduct transformation and nothing else.
4. Distinct C4 proposals are deduplicated on canonical identity; attempts still count every draw.
5. T4 supports two explicitly separate protocols; the retrospective one never reads, requires or
   infers chronology, and support compounds are excluded from recovery references.
6. The pocket experiment's primary measure is the approved directional edit predicates, with
   MaxTan demoted to secondary, paired uncertainty and eligible case counts.
7. The production schedule table is enforced; prefixes are prefixes of ONE ordered stream.
8. T3 is reported as the T3a reasoning and T3b pocket subpanels, with scheduled attempts, matched
   queries and seeds named separately.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from src.covalentformer_eval.cli import ManifestEvidenceError, CliError, run
from src.covalentformer_eval.interventions.pocket import (
    DIRECTIONAL_EDIT_PREDICATES, OPPOSED_PREDICATES, PocketError, edit_satisfies, edit_yield,
    falsification_from_panel, paired_contrast,
)
from src.covalentformer_eval.molkey import mol_key
from src.covalentformer_eval.profiles import (
    PRODUCTION_PROFILES, ProfileError, assert_single_ordered_stream, check_profile,
)
from src.covalentformer_eval.programs.historical import (
    PROTOCOL_CHRONOLOGICAL, PROTOCOL_RETROSPECTIVE, RECOVERY_IMPROVED, RECOVERY_UNKNOWN,
    RECOVERY_UNSUCCESSFUL, ImprovementCriterion, ProgrammeError, build_steps, classify_outcome,
    improvement_fold, measurement_interval, score_step,
)
from src.covalentformer_eval.scoring.cascade import (
    POSE_ADDUCT, POSE_EXACT, POSE_MISMATCH, PROGRAM_CARDS, Verdict, check_pose_identity,
    run_cascade, summarise,
)

from .test_v4_review import (  # shared fixtures; identical molecules keep the two files comparable
    PARENT, REF_A, REF_B, WRONG, WRONG_2, K, accounting, base_rows, manifest, pred, report,
)

CRIT = ImprovementCriterion(endpoint="IC50", min_fold_change=2.0, require_same_assay=True,
                            prespecified_on="2025-12-01")


def m(value, relation=None, assay="A1", endpoint="IC50", units="nM"):
    d = {"endpoint": endpoint, "value": value, "units": units, "assay_id": assay}
    if relation is not None:
        d["relation"] = relation
    return d


def ref(value, relation=None, **kw):
    return {"smiles": REF_A, "measurement": m(value, relation, **kw)}


# =============================================================================================
# 1-2. censoring relations and non-finite values
# =============================================================================================
class TestCensoringIsPreserved:
    def test_a_lower_bound_that_straddles_the_threshold_is_unknown(self):
        """'>10' against 100 at 2x: the true value is anywhere above 10, so 100/true could be
        10x or 0.1x. The bound is consistent with an improvement AND a failure."""
        cat, why = classify_outcome(ref(10.0, ">"), m(100.0), CRIT)
        assert cat == RECOVERY_UNKNOWN
        assert "straddle" in why or "establishes neither" in why

    def test_an_upper_bound_CAN_establish_an_improvement(self):
        """Censoring is preserved, not feared. '<10' against 100 guarantees at least 10x."""
        cat, _ = classify_outcome(ref(10.0, "<"), m(100.0), CRIT)
        assert cat == RECOVERY_IMPROVED

    def test_an_established_improvement_reports_the_GUARANTEED_fold_not_the_nominal_ratio(self):
        f = improvement_fold(ref(10.0, "<"), m(100.0), CRIT)
        assert f == pytest.approx(10.0)            # base_lo / ref_hi, the least favourable corner

    def test_a_lower_bound_CAN_establish_a_failure(self):
        """'>60' against 100 at 2x: even at its most favourable the ratio is 1.67x."""
        cat, why = classify_outcome(ref(60.0, ">"), m(100.0), CRIT)
        assert cat == RECOVERY_UNSUCCESSFUL
        assert "at most" in why

    def test_the_point_case_is_unchanged(self):
        assert classify_outcome(ref(10.0), m(100.0), CRIT)[0] == RECOVERY_IMPROVED
        assert classify_outcome(ref(120.0), m(100.0), CRIT)[0] == RECOVERY_UNSUCCESSFUL
        assert improvement_fold(ref(10.0), m(100.0), CRIT) == pytest.approx(10.0)

    def test_a_censored_BASELINE_is_preserved_too(self):
        """The bound can sit on either side; the baseline is not privileged."""
        assert classify_outcome(ref(10.0), m(100.0, ">"), CRIT)[0] == RECOVERY_IMPROVED
        assert classify_outcome(ref(10.0), m(100.0, "<"), CRIT)[0] == RECOVERY_UNKNOWN

    def test_higher_is_better_censoring_runs_the_other_way(self):
        hib = ImprovementCriterion(endpoint="IC50", direction="higher_is_better",
                                   min_fold_change=2.0, prespecified_on="2025-12-01")
        assert classify_outcome(ref(100.0, ">"), m(10.0), hib)[0] == RECOVERY_IMPROVED
        assert classify_outcome(ref(100.0, "<"), m(10.0), hib)[0] == RECOVERY_UNKNOWN

    @pytest.mark.parametrize("bad", ["~", ">>", "<<", "approx", "=="])
    def test_an_unrecognised_relation_is_never_guessed(self, bad):
        """'>>' as '>' and '>>' as '=' are different claims; '==' is the one synonym accepted."""
        cat, _ = classify_outcome(ref(10.0, bad), m(100.0), CRIT)
        if bad == "==":
            assert cat == RECOVERY_IMPROVED
        else:
            assert cat == RECOVERY_UNKNOWN

    @pytest.mark.parametrize("v", [float("nan"), float("inf"), float("-inf"), "NaN", "Infinity"])
    def test_a_non_finite_measurement_is_never_a_definite_outcome(self, v):
        """In v4 each of these fell through to UNSUCCESSFUL: 100/NaN >= 2 is False and
        100/inf >= 2 is False, so a broken number became a definite experimental verdict."""
        cat, why = classify_outcome(ref(v), m(100.0), CRIT)
        assert cat == RECOVERY_UNKNOWN
        assert "non-finite" in why or "not numeric" in why
        assert improvement_fold(ref(v), m(100.0), CRIT) is None

    def test_a_non_finite_baseline_is_also_unknown(self):
        assert classify_outcome(ref(10.0), m(float("nan")), CRIT)[0] == RECOVERY_UNKNOWN

    def test_measurement_interval_reports_why_rather_than_returning_a_bare_none(self):
        lo, hi, why = measurement_interval(m(float("nan")))
        assert (lo, hi) == (None, None) and "non-finite" in why
        lo, hi, _ = measurement_interval(m(10.0, ">"))
        assert lo == 10.0 and math.isinf(hi)
        lo, hi, _ = measurement_interval(m(10.0, "<"))
        assert (lo, hi) == (0.0, 10.0)

    def test_end_to_end_a_censored_successor_moves_from_improved_to_unknown(self, tmp_path):
        """The reviewer's own case, through the CLI rather than the unit."""
        prog = {
            "programme": "p", "method": "m", "attempts_budget": 2, "k_values": [2],
            "improvement_criterion": {"endpoint": "IC50", "min_fold_change": 2.0,
                                      "prespecified_on": "2025-12-01"},
            "steps": [{"step_id": "s1", "parent_smiles": PARENT, "as_of": "2026-01-01",
                       "baseline_measurement": m(100.0),
                       "references": [{"smiles": REF_A, "published": "2026-06-01",
                                       "measurement": m(10.0, ">")}],
                       "generated": [REF_A, WRONG]}],
        }
        t = report(tmp_path, manifest(programmes=[prog]), base_rows())["T4"]
        row = t["rows"][0]
        assert (row["n_improved"], row["n_unsuccessful"], row["n_unknown"]) == (0, 0, 1)
        assert row["best_measured_recovered_improvement"] is None


# =============================================================================================
# 3. molecular identity between candidate and pose
# =============================================================================================
ZAP = PROGRAM_CARDS["ZAP70"]
CAND_F = "C=CC(=O)Nc1ccc(F)cc1"
CAND_BR = "C=CC(=O)Nc1ccc(Br)cc1"


def pose_of(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    from rdkit.Chem import AllChem
    AllChem.EmbedMolecule(mol, randomSeed=7)
    return Chem.RemoveHs(mol)


class TestPoseIdentity:
    def test_the_matching_pose_is_accepted(self):
        status, _ = check_pose_identity(pose_of(CAND_F), CAND_F, ZAP)
        assert status == POSE_EXACT

    def test_a_different_molecule_is_a_mismatch(self):
        """v4 measured the fluorine pose and credited the bromine candidate."""
        status, why = check_pose_identity(pose_of(CAND_F), CAND_BR, ZAP)
        assert status == POSE_MISMATCH
        assert "not evidence about this one" in why

    def test_the_approved_adduct_transformation_is_allowed(self):
        """A covalent adduct legitimately differs from the free candidate; the card's retro
        transformation undoes exactly that difference and nothing else."""
        adduct = pose_of("OC(=O)C(N)CSCCC(=O)Nc1ccc(F)cc1")       # Cys + the acrylamide
        status, _ = check_pose_identity(adduct, CAND_F, ZAP)
        assert status == POSE_ADDUCT

    def test_an_adduct_of_a_DIFFERENT_candidate_is_still_a_mismatch(self):
        adduct = pose_of("OC(=O)C(N)CSCCC(=O)Nc1ccc(F)cc1")
        assert check_pose_identity(adduct, CAND_BR, ZAP)[0] == POSE_MISMATCH

    def test_a_candidate_that_asserts_no_stereo_is_not_contradicted_by_a_perceived_one(self):
        """A 3D pose always perceives stereo; a bare SMILES often states none. Silence is not
        disagreement, or every chiral candidate with an unspecified centre would be refused."""
        smi = "CC(N)C(=O)Nc1ccccc1"
        pose = Chem.MolFromMolBlock(Chem.MolToMolBlock(pose_of("C[C@H](N)C(=O)Nc1ccccc1")),
                                    removeHs=False)
        assert check_pose_identity(pose, smi, ZAP)[0] == POSE_EXACT

    def test_a_candidate_that_DOES_assert_stereo_is_refused_when_the_pose_disagrees(self):
        pose = Chem.MolFromMolBlock(Chem.MolToMolBlock(pose_of("C[C@H](N)C(=O)Nc1ccccc1")),
                                    removeHs=False)
        status, why = check_pose_identity(pose, "C[C@@H](N)C(=O)Nc1ccccc1", ZAP)
        assert status == POSE_MISMATCH
        assert "stereochem" in why

    def test_a_mismatched_pose_is_UNSCORED_on_both_geometric_stages_never_passed(self):
        sg = np.array([0.0, 0.0, 0.0])
        res = run_cascade(CAND_BR, ZAP, mol3d=pose_of(CAND_F), sg_pos=sg)
        assert res.verdict("C3") is Verdict.UNSCORED
        assert res.verdict("C4") is Verdict.UNSCORED
        assert res.pose_identity == POSE_MISMATCH

    def test_the_mismatch_count_is_reported_separately_from_no_pose(self):
        """Missing evidence, uncreditable evidence and MISATTRIBUTED evidence are three different
        findings about a run, and a mislabelled pose archive must not hide inside 'no pose'."""
        sg = np.array([0.0, 0.0, 0.0])
        s = summarise([run_cascade(CAND_BR, ZAP, mol3d=pose_of(CAND_F), sg_pos=sg),
                       run_cascade(CAND_F, ZAP)])
        assert s["n_unscored_pose_mismatch"] == 1
        assert s["n_unscored_no_pose"] == 1

    def test_end_to_end_a_mismatched_pose_earns_no_c4_credit(self, tmp_path):
        committed = json.loads((Path(__file__).resolve().parents[2]
                                / "dry_run" / "manifest.json").read_text())
        arm = committed["mol1"]["methods"][0]
        c = arm["candidates"][0]
        arm["candidates"] = [dict(c, smiles=c["smiles"].replace("(F)", "(Br)"))]
        t = report(tmp_path, manifest(mol1=committed["mol1"]), base_rows())["T5"]
        row = t["rows"][0]
        assert row["distinct_c4_proposals"] == 0
        assert row["unscored_pose_mismatch"] == 1


# =============================================================================================
# 4. canonical deduplication of distinct proposals
# =============================================================================================
class TestDistinctProposalsAreCanonical:
    def test_one_molecule_written_two_ways_is_one_proposal_but_two_attempts(self, tmp_path):
        committed = json.loads((Path(__file__).resolve().parents[2]
                                / "dry_run" / "manifest.json").read_text())
        arm = committed["mol1"]["methods"][0]
        c = arm["candidates"][0]
        assert K(c["smiles"]) == K("Fc1ccc(NC(=O)C=C)cc1"), "the aliases must be one molecule"
        arm["candidates"] = [c, dict(c, candidate_id="alias", smiles="Fc1ccc(NC(=O)C=C)cc1")]
        row = report(tmp_path, manifest(mol1=committed["mol1"]), base_rows())["T5"]["rows"][0]
        assert row["attempts"] == 2, "every draw still counts as an attempt"
        assert row["distinct_c4_proposals"] == 1


# =============================================================================================
# 5. the two T4 protocols
# =============================================================================================
RETRO_CARD = {
    "programme": "retro", "method": "m", "protocol": PROTOCOL_RETROSPECTIVE,
    "attempts_budget": 3, "k_values": [3],
    "improvement_criterion": {"endpoint": "IC50", "min_fold_change": 2.0,
                              "prespecified_on": "2025-12-01"},
    "steps": [{"step_id": "s1", "parent_smiles": PARENT,
               "baseline_measurement": m(100.0),
               "references": [
                   {"smiles": WRONG, "support": True, "measurement": m(90.0)},
                   {"smiles": REF_A, "measurement": m(10.0)},
                   {"smiles": WRONG_2, "measurement": m(120.0)},
                   {"smiles": REF_B, "measurement": m(10.0, ">")},
               ],
               "generated": [REF_A, REF_B, WRONG_2]}],
}


class TestRetrospectiveProtocol:
    def test_the_retrospective_protocol_needs_no_dates(self):
        steps = build_steps(RETRO_CARD)
        assert steps[0].as_of is None and steps[0].protocol == PROTOCOL_RETROSPECTIVE

    def test_chronological_replay_still_refuses_a_step_with_no_date(self):
        card = dict(RETRO_CARD, protocol=PROTOCOL_CHRONOLOGICAL)
        with pytest.raises(ProgrammeError, match="as_of"):
            build_steps(card)

    def test_a_retrospective_step_may_not_also_declare_a_cutoff(self):
        """A date here could only mislead a reader into thinking one was applied."""
        card = json.loads(json.dumps(RETRO_CARD))
        card["steps"][0]["as_of"] = "2026-01-01"
        with pytest.raises(ProgrammeError, match="no cutoff"):
            build_steps(card)

    def test_no_chronological_category_exists_and_scoring_one_is_refused(self):
        """Not zero -- absent. n_future == 0 would assert that nothing was published after a
        cutoff the run never had."""
        step = build_steps(RETRO_CARD)[0]
        assert set(step.categorised_references()) == {
            RECOVERY_IMPROVED, RECOVERY_UNSUCCESSFUL, RECOVERY_UNKNOWN}
        with pytest.raises(ProgrammeError, match="no 'future' category|has no 'future'"):
            score_step(step, [REF_A], k=3, mode="future")

    def test_eligible_measured_analogues_are_classified_three_ways(self):
        cats = build_steps(RETRO_CARD)[0].categorised_references()
        assert [r["smiles"] for r in cats[RECOVERY_IMPROVED]] == [REF_A]
        assert [r["smiles"] for r in cats[RECOVERY_UNSUCCESSFUL]] == [WRONG_2]
        assert [r["smiles"] for r in cats[RECOVERY_UNKNOWN]] == [REF_B]   # censored, straddling

    def test_support_compounds_are_excluded_from_recovery_references(self):
        step = build_steps(RETRO_CARD)[0]
        assert [r["smiles"] for r in step.support_references()] == [WRONG]
        assert WRONG not in [r["smiles"] for r in step.recovery_references()]
        assert WRONG not in [r["smiles"] for r in step.measured_analogues()]

    def test_a_support_compound_is_excluded_under_chronological_replay_too(self):
        card = {
            "programme": "p", "method": "m", "attempts_budget": 2, "k_values": [2],
            "steps": [{"step_id": "s1", "parent_smiles": PARENT, "as_of": "2026-01-01",
                       "references": [{"smiles": WRONG, "support": True,
                                       "published": "2026-06-01"},
                                      {"smiles": REF_A, "published": "2026-06-01"}]}],
        }
        step = build_steps(card)[0]
        assert [r["smiles"] for r in step.prospective_references()] == [REF_A]

    def test_the_two_protocols_cannot_share_a_programme_row(self, tmp_path):
        card = json.loads(json.dumps(RETRO_CARD))
        card["steps"].append({"step_id": "s2", "parent_smiles": PARENT,
                              "protocol": PROTOCOL_CHRONOLOGICAL, "as_of": "2026-01-01",
                              "references": [], "generated": []})
        with pytest.raises(ManifestEvidenceError, match="more than one protocol"):
            report(tmp_path, manifest(programmes=[card]), base_rows())

    def test_end_to_end_the_retrospective_row_states_its_protocol_and_hides_no_chronology(
            self, tmp_path):
        t = report(tmp_path, manifest(programmes=[RETRO_CARD]), base_rows())["T4"]
        row = t["rows"][0]
        assert row["protocol"] == PROTOCOL_RETROSPECTIVE
        assert row["n_known"] is None and row["n_future"] is None      # absent, not 0
        assert (row["n_improved"], row["n_unsuccessful"], row["n_unknown"]) == (1, 1, 1)
        assert row["n_support_excluded"] == 1
        assert row["evidence_coverage"] is None          # a chronological diagnostic, not 0.000
        assert "protocol" in t["columns"]

    def test_the_committed_dry_run_exercises_both_protocols(self):
        data = json.loads((Path(__file__).resolve().parents[2]
                           / "dry_run" / "report.json").read_text())
        t4 = next(t for t in data["tables"] if t["table_id"] == "T4")
        assert {r["protocol"] for r in t4["rows"]} == {
            PROTOCOL_CHRONOLOGICAL, PROTOCOL_RETROSPECTIVE}


# =============================================================================================
# 6. the pocket intervention panel
# =============================================================================================
class TestDirectionalEditPredicates:
    def test_every_predicate_has_an_explicit_opposite(self):
        """A generator that makes every molecule bigger scores 1.0 on 'grow_into_pocket' with no
        pocket information at all. The opposed arm is what separates direction from monotonicity."""
        assert set(OPPOSED_PREDICATES) == set(DIRECTIONAL_EDIT_PREDICATES)
        for name, other in OPPOSED_PREDICATES.items():
            assert OPPOSED_PREDICATES[other] == name

    def test_a_predicate_reads_the_direction_not_the_magnitude(self):
        assert edit_satisfies("add_halogen", PARENT, REF_A) is True
        assert edit_satisfies("remove_halogen", PARENT, REF_A) is False

    def test_an_echo_is_undecidable_not_a_wrong_direction(self):
        """An echo is no edit, not an edit the wrong way; scoring it False would let an idle
        model read as merely misdirected."""
        assert edit_satisfies("add_halogen", PARENT, PARENT) is None

    def test_an_unapproved_predicate_is_refused(self):
        with pytest.raises(PocketError, match="frozen configuration"):
            edit_satisfies("make_it_better", PARENT, REF_A)

    def test_the_denominator_is_the_SCHEDULE_not_what_came_back(self):
        y = edit_yield(PARENT, [REF_A, REF_A, PARENT], "add_halogen", attempts=50)
        assert y.unique_edits == 1 and y.n_echo == 1
        assert y.appropriate_unique_edits == 1
        assert y.appropriate_per_attempt == pytest.approx(1 / 50)

    def test_paired_uncertainty_is_absent_rather_than_faked_on_one_pair(self):
        r = paired_contrast([0.3])
        assert r["ci_low"] is None and "at least two" in r["uncertainty_unavailable"]
        r2 = paired_contrast([0.3, 0.3, 0.3])
        assert r2["ci_low"] is not None and r2["p_value"] is not None

    def test_the_falsification_verdict_needs_an_interval_and_says_so_when_it_has_none(self):
        assert falsification_from_panel({"n_pairs": 1}, {})["verdict"] == "unavailable"
        straddles = {"n_pairs": 4, "ci_low": -0.2, "ci_high": 0.1, "mean_diff": -0.05}
        assert falsification_from_panel(straddles, {})["verdict"] == "not_reading_pocket"
        clear = {"n_pairs": 4, "ci_low": -0.4, "ci_high": -0.1, "mean_diff": -0.25}
        assert falsification_from_panel(clear, {})["verdict"] == "discriminates"


class TestPocketPanelThroughTheCli:
    def _panel(self, tmp_path):
        from .test_v4_review import POCKET_EXPERIMENT
        report(tmp_path, manifest(pocket_experiment=POCKET_EXPERIMENT), base_rows())
        return accounting(tmp_path)["derived_sections"]["T3b"]["panel"]

    def test_the_schedule_is_declared_and_not_inferred_from_the_maxtan_prefix(self, tmp_path):
        from .test_v4_review import POCKET_EXPERIMENT
        exp = {k: v for k, v in POCKET_EXPERIMENT.items() if k != "scheduled_attempts"}
        with pytest.raises(ManifestEvidenceError, match="scheduled_attempts"):
            report(tmp_path, manifest(pocket_experiment=exp), base_rows())

    def test_all_three_contrasts_are_computed_with_their_own_controls(self, tmp_path):
        got = {c["contrast"]: c for c in self._panel(tmp_path)["contrasts"]}
        assert got["consensus_versus_absent_gain"]["control_condition"] == "pocket_omitted"
        assert got["alternative_pose_robustness"]["arm_condition"] == "alternative_pose"
        assert got["counterfactual_redirection"]["control_condition"] == "pocket_given"

    def test_eligible_and_ineligible_queries_are_counted_never_dropped(self, tmp_path):
        from .test_v4_review import POCKET_EXPERIMENT
        exp = json.loads(json.dumps(POCKET_EXPERIMENT))
        del exp["queries"][0]["approved_edit"]          # one query has no prespecified direction
        report(tmp_path, manifest(pocket_experiment=exp), base_rows())
        panel = accounting(tmp_path)["derived_sections"]["T3b"]["panel"]
        assert panel["n_eligible_queries"] == 1 and panel["n_ineligible_queries"] == 1
        assert panel["ineligible_queries"][0]["query_id"] == "pq1"
        # Every contrast that has a matched pair at all must COUNT pq1 rather than quietly scoring
        # the other query and reporting the result as if the subset were one query wide.
        with_pairs = [c for c in panel["contrasts"] if c["n_arms_paired"]]
        assert with_pairs
        for c in with_pairs:
            assert c["n_ineligible_no_predicate"] == 1
            assert c["n_eligible"] == c["n_arms_paired"] - 1
        # A contrast whose ARM asset is absent has no pairs, and that is reported as an
        # unavailable arm rather than as a measured zero effect.
        no_pairs = [c for c in panel["contrasts"] if not c["n_arms_paired"]]
        for c in no_pairs:
            assert c["mean_diff"] is None and c["n_pairs"] == 0
        assert panel["availability"]["alternative_pose"]["unavailable"] == 2

    def test_a_direction_chosen_without_a_date_is_refused(self, tmp_path):
        from .test_v4_review import POCKET_EXPERIMENT
        exp = json.loads(json.dumps(POCKET_EXPERIMENT))
        del exp["queries"][0]["approved_edit"]["prespecified_on"]
        with pytest.raises(PocketError, match="prespecified_on"):
            report(tmp_path, manifest(pocket_experiment=exp), base_rows())

    def test_maxtan_is_recorded_as_secondary_and_the_panel_says_so(self, tmp_path):
        panel = self._panel(tmp_path)
        assert "SECONDARY" in panel["maxtan_role"]
        assert "directional" in panel["primary_measure"]


# =============================================================================================
# 7. the production schedule table
# =============================================================================================
class TestProductionProfiles:
    @pytest.mark.parametrize("experiment,attempts,prefixes", [
        ("literature", 50, [1, 10, 50]),
        ("interventions", 50, [50]),
        ("historical", 100, [10, 50, 100]),
        ("fgfr4_pilot", 100, [1, 10, 50, 100]),
    ])
    def test_the_decided_schedule_is_accepted(self, experiment, attempts, prefixes):
        seeds = PRODUCTION_PROFILES[experiment].seeds
        assert check_profile(experiment, attempts, prefixes, seeds=seeds)["prefixes_pinned"]

    def test_t5_zap70_carries_its_1024_schedule(self):
        assert PRODUCTION_PROFILES["mol1_zap70"].scheduled_attempts == 1024

    def test_the_t5_prefix_grid_is_the_seven_pinned_prefixes(self):
        """SUPERSEDED 2026-12-24. v5 shipped this grid as None because no prior specification
        existed in the package; the seven prefixes have since been given."""
        assert PRODUCTION_PROFILES["mol1_zap70"].prefixes == (1, 10, 50, 100, 256, 512, 1024)

    def test_a_wrong_production_schedule_is_rejected_not_clamped(self):
        with pytest.raises(ProfileError, match="REJECTED, never clamped"):
            check_profile("historical", 50, [10, 50])

    def test_every_mismatch_is_listed_at_once(self):
        with pytest.raises(ProfileError) as e:
            check_profile("interventions", 10, [10], seeds=1)
        assert str(e.value).count("\n  - ") >= 2

    def test_fixtures_are_allowed_but_a_prefix_above_the_schedule_never_is(self):
        check_profile("historical", 3, [1, 3], profile="fixture")
        with pytest.raises(ProfileError, match="exceeds the scheduled attempt budget"):
            check_profile("historical", 3, [1, 5], profile="fixture")

    def test_a_prefix_must_come_from_ONE_ordered_stream(self):
        """Separate runs per K make Hit@K non-monotone in K and turn every incremental-hits
        figure into a comparison of two samples."""
        with pytest.raises(ProfileError, match="FIRST N of ONE ordered stream"):
            assert_single_ordered_stream({"generated_at_10": [REF_A]}, "step 's1'")
        assert_single_ordered_stream({"generated": [REF_A]}, "step 's1'") is None

    def test_a_real_run_may_not_declare_the_fixture_profile(self, tmp_path):
        man = manifest(source="real", profile="fixture")
        with pytest.raises(CliError, match="production"):
            report(tmp_path, man, base_rows())

    def test_an_unknown_profile_is_refused(self, tmp_path):
        with pytest.raises(CliError, match="profile must be one of"):
            report(tmp_path, manifest(profile="whatever"), base_rows())

    def test_the_profile_travels_into_the_accounting(self, tmp_path):
        report(tmp_path, manifest(), base_rows())
        acct = accounting(tmp_path)
        assert acct["profile"] == "fixture"
        assert acct["production_profiles"]["historical"]["prefixes"] == [10, 50, 100]


# =============================================================================================
# 8. the T3a / T3b split
# =============================================================================================
class TestT3Subpanels:
    def _t3(self, tmp_path):
        from .test_v4_review import POCKET_EXPERIMENT
        return report(tmp_path, manifest(pocket_experiment=POCKET_EXPERIMENT),
                      base_rows())["T3"]

    def test_t3_is_reported_as_two_named_subpanels(self, tmp_path):
        t = self._t3(tmp_path)
        assert [s["table_id"] for s in t["subpanels"]] == ["T3a", "T3b"]
        assert t["notes"]["subpanels"] == ["T3a", "T3b"]

    def test_the_three_denominators_are_named_separately_on_both_subpanels(self, tmp_path):
        """v4 had ONE column called 'n': scheduled attempts on a case row, matched query pairs on
        a pocket row, and nothing said which."""
        for s in self._t3(tmp_path)["subpanels"]:
            for col in ("scheduled_attempts", "matched_queries", "seeds"):
                assert col in s["columns"], (s["table_id"], col)
        assert "n" not in {c for s in self._t3(tmp_path)["subpanels"] for c in s["columns"]}

    def test_each_subpanel_carries_its_own_no_pooling_caveat(self, tmp_path):
        for s in self._t3(tmp_path)["subpanels"]:
            assert any("never pooled into the primary results" in c or
                       "never pooled into the primary results (T1/T2)" in c
                       for c in s["caveats"]), s["table_id"]

    def test_t4_and_t5_keep_their_positions_in_the_table_list(self, tmp_path):
        """Two delivered reviewer test files index the report's table list BY POSITION. T3 stays
        ONE top-level table with two subpanels precisely so t[4] and t[5] still mean T4 and T5."""
        data = json.loads((Path(__file__).resolve().parents[2]
                           / "dry_run" / "report.json").read_text())
        ids = [t["table_id"] for t in data["tables"]]
        assert ids == ["T0", "T1", "T2", "T3", "T4", "T5"]
        assert ids[4] == "T4" and ids[5] == "T5"
