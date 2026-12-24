"""The v5-review findings (2026-12-24). Both were reproduced against the v5 tree first.

**Defect 1 — the production budget gate reached only two of five tasks.** The reviewer set the
dry-run manifest to ``source: "real"``, ``profile: "production"`` and removed the programme and
pocket blocks, and the CLI accepted a five-attempt literature schedule, a five-attempt
single-seed reasoning case and a five-candidate Mol1. T4 refused correctly, so the refusal path
existed and worked; it was wired into ``_prefix_budgets`` (T4) and ``_pocket_from_evidence`` (T3b)
and nowhere else. Every task now routes through one ``_check_task_profile``.

**Defect 2 — support exclusion was per RECORD, not per MOLECULE.** The reviewer duplicated an
improved retrospective reference, marked only the duplicate ``support: true``, and the original
stayed eligible for a perfect recovery. Measured on the v5 tree:

    recovery_references: ['c1cc(F)c(CC(=O)N)cc1', 'CCOc1ccc(CC(=O)N)cc1']
    improved hit on a support molecule: True

and with the duplicate spelled differently (``NC(=O)Cc1ccccc1F``) it was still True, so string
equality would not have fixed it either. Resolution: **exclude the molecule globally within the
task**, on canonical identity, and report the conflict. See ``ProgrammeStep.support_conflicts``
for why global exclusion rather than rejecting a conflicting card.

T5's prefix grid was also pinned this round: 1, 10, 50, 100, 256, 512, 1024.
"""
from __future__ import annotations

import json

import pytest

from src.covalentformer_eval.cli import ManifestEvidenceError, run
from src.covalentformer_eval.molkey import mol_key
from src.covalentformer_eval.profiles import PRODUCTION_PROFILES
from src.covalentformer_eval.programs.historical import (
    PROTOCOL_RETROSPECTIVE, RECOVERY_IMPROVED, build_steps, score_step,
)

from .test_v4_review import (
    PARENT, REF_A, REF_B, WRONG, WRONG_2, K, accounting, base_rows, manifest, pred, report,
)

ALIAS_OF_REF_A = "NC(=O)Cc1ccccc1F"      # the same molecule as REF_A, written differently


def meas(v):
    return {"endpoint": "IC50", "value": v, "units": "nM", "assay_id": "A1"}


# =============================================================================================
# 1. the production budget gate reaches every task
# =============================================================================================
#: A manifest that is LEGAL at production size everywhere except where a test breaks it. Built so
#: each task's refusal is reached on its own merits instead of being masked by an earlier one.
def production(**over):
    man = manifest(**over)
    man["source"] = "real"
    man["profile"] = "production"
    man["budget"] = 50
    man["k_values"] = [1, 10, 50]
    man["scheduled"] = {"m": 100}
    return man


#: The canonical case card shape (as test_v2_corrections.CASE_EVIDENCE) at PRODUCTION size:
#: 50 scheduled attempts per condition and 3 matched seeds.
CASE_OK = {
    "case_id": "c1",
    "parent_smiles": PARENT,
    "objective": "stability",
    "h_a": "block ring oxidation",
    "h_b": "reach the polar contact",
    "premise_changed": "which liability limits the series",
    "family_a": {"family_id": "aryl_fluoride", "description": "F on ring", "smarts": "c[F]"},
    "family_b": {"family_id": "nitrile", "description": "nitrile", "smarts": "[C]#[N]"},
    "approved_by": ["r1", "r2"],
    "n_attempts_per_condition": 50,
    "seeds": 3,
    "candidates": {"h_a": [REF_A], "h_b": [REF_B]},
}

MOL1_OK = {
    "split": {"leakage_checked": True, "allows_one_leg_pairs": False},
    "programme_card": "ZAP70",
    "scheduled_attempts": 1024,
    "k_values": [1, 10, 50, 100, 256, 512, 1024],
    "parent_smiles": "C=CC(=O)Nc1ccccc1",
    "methods": [{"method": "m_x", "candidates": ["C=CC(=O)Nc1ccc(F)cc1"]}],
}


class TestProductionBudgetsAreEnforcedPerTask:
    def test_t1_t2_literature_under_budget_is_refused(self, tmp_path):
        man = production()
        man["budget"] = 5
        man["k_values"] = [5]
        with pytest.raises(ManifestEvidenceError) as e:
            report(tmp_path, man, base_rows())
        assert "T1/T2 literature" in str(e.value)
        assert "scheduled_attempts is 5" in str(e.value)
        assert "REJECTED, never clamped" in str(e.value)

    def test_t3a_reasoning_under_budget_is_refused(self, tmp_path):
        case = dict(CASE_OK, n_attempts_per_condition=5, seeds=1,
                    candidates={"h_a": [REF_A], "h_b": [REF_B]})
        with pytest.raises(ManifestEvidenceError) as e:
            report(tmp_path, production(case_scores=[case]), base_rows())
        msg = str(e.value)
        assert "T3 interventions" in msg
        assert "scheduled_attempts is 5" in msg
        assert "seeds is 1" in msg and "3 matched seeds" in msg

    def test_t3a_with_the_right_attempts_but_one_seed_is_still_refused(self, tmp_path):
        """50 x 3 MATCHED seeds. Fifty attempts on one seed is not the schedule."""
        case = dict(CASE_OK, seeds=1)
        with pytest.raises(ManifestEvidenceError, match="3 matched seeds"):
            report(tmp_path, production(case_scores=[case]), base_rows())

    def test_t5_mol1_without_a_declared_schedule_is_refused(self, tmp_path):
        mol1 = {k: v for k, v in MOL1_OK.items()
                if k not in ("scheduled_attempts", "k_values")}
        with pytest.raises(ManifestEvidenceError, match="must declare 'scheduled_attempts'"):
            report(tmp_path, production(case_scores=[CASE_OK], mol1=mol1), base_rows())

    def test_t5_mol1_under_budget_is_refused(self, tmp_path):
        mol1 = dict(MOL1_OK, scheduled_attempts=5, k_values=[1, 5])
        with pytest.raises(ManifestEvidenceError) as e:
            report(tmp_path, production(case_scores=[CASE_OK], mol1=mol1), base_rows())
        assert "T5 ZAP70" in str(e.value)

    def test_t5_cannot_return_more_candidates_than_it_was_budgeted(self, tmp_path):
        """Profile-independent: the budget is what was ASKED for, the candidates are what was
        DELIVERED, and a delivery beyond the budget is not a delivery. Checked under the fixture
        profile because under production the schedule mismatch fires first and would mask it."""
        mol1 = dict(MOL1_OK, scheduled_attempts=1, k_values=[1],
                    methods=[{"method": "m_x", "candidates": ["C=CC(=O)Nc1ccc(F)cc1", REF_A]}])
        with pytest.raises(ManifestEvidenceError, match="against a declared schedule"):
            report(tmp_path, manifest(mol1=mol1), base_rows())

    def test_t4_historical_under_budget_is_still_refused(self, tmp_path):
        """The path that already worked, kept under test now that it shares the gate."""
        prog = {"programme": "p", "method": "m", "attempts_budget": 5, "k_values": [1, 5],
                "steps": [{"step_id": "s1", "parent_smiles": PARENT, "as_of": "2026-01-01",
                           "references": [], "generated": [REF_A]}]}
        with pytest.raises(ManifestEvidenceError, match="T4 historical"):
            report(tmp_path, production(case_scores=[CASE_OK], programmes=[prog]), base_rows())

    def test_a_fully_legal_production_manifest_is_accepted(self, tmp_path):
        """The gate must refuse the wrong schedule, not every schedule."""
        t = report(tmp_path, production(case_scores=[CASE_OK], mol1=MOL1_OK), base_rows())
        assert t["T5"]["rows"][0]["attempts"] == 1
        assert accounting(tmp_path)["profile"] == "production"

    def test_small_deterministic_fixtures_still_run_under_the_fixture_profile(self, tmp_path):
        """'Enforce these in production profiles while allowing small deterministic fixtures':
        the gate keys on the declared profile, never on the size of the run."""
        case = dict(CASE_OK, n_attempts_per_condition=2, seeds=1,
                    candidates={"h_a": [REF_A], "h_b": [REF_B]})
        mol1 = dict(MOL1_OK, scheduled_attempts=1, k_values=[1])
        t = report(tmp_path, manifest(case_scores=[case], mol1=mol1), base_rows())
        assert t["T3"]["subpanels"][0]["rows"][0]["scheduled_attempts"] == 2
        assert accounting(tmp_path)["profile"] == "fixture"

    def test_the_same_small_numbers_are_refused_once_the_profile_says_production(self, tmp_path):
        """The identical evidence, one field changed. This is the whole shape of the gate."""
        case = dict(CASE_OK, n_attempts_per_condition=2, seeds=1,
                    candidates={"h_a": [REF_A], "h_b": [REF_B]})
        mol1 = dict(MOL1_OK, scheduled_attempts=1, k_values=[1])
        ok = manifest(case_scores=[case], mol1=mol1)
        report(tmp_path, ok, base_rows(), out="as_fixture")
        bad = dict(ok, source="real", profile="production")
        with pytest.raises(ManifestEvidenceError):
            report(tmp_path, bad, base_rows(), out="as_production")


# =============================================================================================
# 2. support molecules are excluded by canonical identity, task-wide
# =============================================================================================
def retro_card(references, generated=(REF_A,)):
    return {
        "programme": "retro", "method": "m", "protocol": PROTOCOL_RETROSPECTIVE,
        "attempts_budget": 3, "k_values": [3],
        "improvement_criterion": {"endpoint": "IC50", "min_fold_change": 2.0,
                                  "prespecified_on": "2025-12-01"},
        "steps": [{"step_id": "s1", "parent_smiles": PARENT,
                   "baseline_measurement": meas(100.0),
                   "references": list(references), "generated": list(generated)}],
    }


class TestSupportExclusionIsPerMolecule:
    def test_a_duplicated_improved_reference_marked_support_is_no_longer_recoverable(self):
        """The reviewer's exact case. On v5 this scored a perfect recovery."""
        step = build_steps(retro_card([
            {"smiles": REF_A, "support": True, "measurement": meas(10.0)},
            {"smiles": REF_A, "measurement": meas(10.0)},
            {"smiles": WRONG_2, "measurement": meas(120.0)},
        ]))[0]
        assert REF_A not in [r["smiles"] for r in step.recovery_references()]
        sc = score_step(step, [REF_A], k=3, mode=RECOVERY_IMPROVED)
        assert sc.n_references == 0
        # None, not False: there is nothing to recover, which is not a failure to recover.
        assert sc.hit is None

    def test_exclusion_is_canonical_identity_not_string_equality(self):
        assert mol_key(ALIAS_OF_REF_A).key == mol_key(REF_A).key
        step = build_steps(retro_card([
            {"smiles": REF_A, "support": True, "measurement": meas(10.0)},
            {"smiles": ALIAS_OF_REF_A, "measurement": meas(10.0)},
        ]))[0]
        assert step.recovery_references() == []
        assert score_step(step, [REF_A], k=3, mode=RECOVERY_IMPROVED).hit is None

    def test_a_molecule_supported_at_ONE_step_is_excluded_at_EVERY_step(self):
        """Task-wide. A compound served at one decision point was served."""
        card = retro_card([{"smiles": REF_A, "support": True, "measurement": meas(10.0)}])
        card["steps"].append({"step_id": "s2", "parent_smiles": PARENT,
                              "baseline_measurement": meas(100.0),
                              "references": [{"smiles": REF_A, "measurement": meas(10.0)},
                                             {"smiles": REF_B, "measurement": meas(10.0)}],
                              "generated": [REF_A]})
        s2 = build_steps(card)[1]
        assert [r["smiles"] for r in s2.recovery_references()] == [REF_B]

    def test_the_conflict_is_counted_rather_than_hidden(self):
        step = build_steps(retro_card([
            {"smiles": REF_A, "support": True, "measurement": meas(10.0)},
            {"smiles": REF_A, "measurement": meas(10.0)},
            {"smiles": WRONG_2, "measurement": meas(120.0)},
        ]))[0]
        assert len(step.support_references()) == 1
        assert [r["smiles"] for r in step.support_conflicts()] == [REF_A]

    def test_an_unrelated_reference_is_untouched(self):
        """The exclusion must be a scalpel: only the supported molecule leaves."""
        step = build_steps(retro_card([
            {"smiles": REF_A, "support": True, "measurement": meas(10.0)},
            {"smiles": WRONG_2, "measurement": meas(120.0)},
        ]))[0]
        assert [r["smiles"] for r in step.recovery_references()] == [WRONG_2]

    def test_it_holds_under_chronological_replay_too(self):
        card = {"programme": "p", "method": "m", "attempts_budget": 2, "k_values": [2],
                "steps": [{"step_id": "s1", "parent_smiles": PARENT, "as_of": "2026-01-01",
                           "references": [
                               {"smiles": REF_A, "support": True, "published": "2026-06-01"},
                               {"smiles": ALIAS_OF_REF_A, "published": "2026-06-01"},
                               {"smiles": REF_B, "published": "2026-06-01"}],
                           "generated": [REF_A]}]}
        step = build_steps(card)[0]
        assert [r["smiles"] for r in step.prospective_references()] == [REF_B]

    def test_the_conflict_count_reaches_the_report(self, tmp_path):
        card = retro_card([
            {"smiles": REF_A, "support": True, "measurement": meas(10.0)},
            {"smiles": REF_A, "measurement": meas(10.0)},
            {"smiles": WRONG_2, "measurement": meas(120.0)},
        ])
        t = report(tmp_path, manifest(programmes=[card]), base_rows())["T4"]
        row = t["rows"][0]
        assert row["n_support_excluded"] == 1
        assert row["n_support_identity_conflicts"] == 1
        assert row["n_improved"] == 0, "the supported molecule must not count as an outcome"
        assert "n_support_identity_conflicts" in t["columns"]
        assert any("per MOLECULE and task-wide" in c for c in t["caveats"])


# =============================================================================================
# 3. the pinned T5 prefix grid
# =============================================================================================
class TestT5PrefixGrid:
    def test_the_seven_prefixes_are_pinned(self):
        assert PRODUCTION_PROFILES["mol1_zap70"].prefixes == (1, 10, 50, 100, 256, 512, 1024)
        assert PRODUCTION_PROFILES["mol1_zap70"].scheduled_attempts == 1024

    def test_a_production_mol1_must_declare_exactly_that_grid(self, tmp_path):
        mol1 = dict(MOL1_OK, k_values=[1, 10, 50, 100, 1024])      # 256 and 512 missing
        with pytest.raises(ManifestEvidenceError, match="prefixes are"):
            report(tmp_path, production(case_scores=[CASE_OK], mol1=mol1), base_rows())

    def test_every_prefix_is_nested_and_achievable(self):
        """1 < 10 < 50 < 100 < 256 < 512 < 1024, and the largest IS the schedule, so every
        prefix is a cut of the same 1024-attempt stream rather than a budget of its own."""
        prof = PRODUCTION_PROFILES["mol1_zap70"]
        ks = list(prof.prefixes)
        assert ks == sorted(ks)
        assert max(ks) == prof.scheduled_attempts
        assert all(k <= prof.scheduled_attempts for k in ks)

    def test_the_largest_prefix_equals_the_schedule_in_every_profile(self):
        """Across all five schedules. A grid whose top prefix fell short of the schedule would
        mean attempts were generated and then never scored at any reported K."""
        for name, prof in PRODUCTION_PROFILES.items():
            assert max(prof.prefixes) == prof.scheduled_attempts, name
