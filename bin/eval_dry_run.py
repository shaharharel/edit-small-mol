"""Deterministic end-to-end dry run: mock PREDICTIONS through the real evaluation machinery.

WHAT THIS REPLACES. The previous version assembled report tables directly, hardcoding every
per-query hit column to None and manufacturing "intervention effects" by subtracting a constant
derived from the length of each condition's name. It rendered a complete-looking report in which
no number had been computed from anything. Those were report fixtures, not an evaluation, and the
fact that they rendered cleanly is exactly what made them dangerous.

Here nothing is a finished metric. The script writes a prediction JSONL and a manifest, then
hands both to the ordinary CLI, which runs eligibility, reference construction (D/E/S/P), attempt
reconciliation, chemical scoring, interventions and aggregation exactly as it would for a real
model. Every figure in the output was derived from the mock predictions by the same code that
will score real ones.

THE PREDICTIONS ARE MOCK; THE MACHINERY IS REAL. Every table is stamped FIXTURE because the
manifest declares source="fixture". This is a wiring test and a reproducibility check, never a
scientific result.

Three mock methods, chosen so the scoring has something to distinguish:
  * m_full    - recovers the referenced products, and repeats one. Should hit; the repeat must
                not count twice.
  * m_echo    - returns the input molecule every time. Must score zero everywhere: an echo is
                not a design.
  * m_partial - returns one reference, some valid-but-wrong structures, declares one attempt
                invalid, errors on another, and SILENTLY DROPS its last attempt. That exercises
                all three ways a budget slot goes unused, each of which must reduce validity
                rather than shrink the denominator.

Determinism: fixed seed, fixed molecules, sorted iteration, no clock or filesystem ordering in
any decision. Running twice produces byte-identical output, which is what makes it a regression
test.

    python experiments/covalentformer/v9_3_1/eval_dry_run.py --out data/eval_dry_run
"""
from __future__ import annotations

import json
import os
import sys

# Find the root that holds src/covalentformer_eval by walking upward, rather than assuming a
# fixed depth. This file sits three levels down in the repository and one level down in the
# review package, so a hardcoded "../../.." works in exactly one of the two layouts -- and it
# fails at import, before any message explains why.
def _project_root():
    here = os.path.dirname(os.path.abspath(__file__))
    cur = here
    for _ in range(6):
        if os.path.isdir(os.path.join(cur, "src", "covalentformer_eval")):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    raise SystemExit(
        f"cannot locate src/covalentformer_eval above {here}. Run this from the repository or "
        f"from an unpacked review package.")


sys.path.insert(0, _project_root())

from src.covalentformer_eval.cli import run                      # noqa: E402
from src.covalentformer_eval.io.predictions import (             # noqa: E402
    parse_row, write_predictions,
)
from src.covalentformer_eval.molkey import mol_key               # noqa: E402

SEED = 20261223
BUDGET = 5

#: Deliberately NOT drawn from the corpus: a dry run must not depend on, or disclose, real data.
PARENT = "c1ccc(CC(=O)N)cc1"                    # phenylacetamide
PARENT_2 = "c1ccc(CC(=O)NCC)cc1"                # N-ethyl analogue
REF_A = "c1cc(F)c(CC(=O)N)cc1"                  # fluorinated
REF_B = "N#Cc1ccc(CC(=O)N)cc1"                  # nitrile
WRONG_1 = "c1ccc(CC(=O)NC)cc1"                  # N-methylated: valid, not a reference
WRONG_2 = "CCOc1ccc(CC(=O)N)cc1"                # ethoxy: valid, not a reference


def K(s):
    return mol_key(s).key


POSE_FIXTURE_DIR = os.path.join(_project_root(), "tests", "covalentformer_eval", "fixtures")
POSE_LIGAND_FILE = "pose_ligand.mol"


def _pose_meta():
    with open(os.path.join(POSE_FIXTURE_DIR, "poses.json")) as fh:
        return json.load(fh)


def _pose(name: str) -> dict:
    """One committed pose, INLINED into the manifest.

    The CLI also accepts ``molblock_file`` and resolves it relative to the manifest, which is the
    right form for a real run whose poses are large SDFs. The dry run inlines instead, because the
    independent reviewer's tests copy this manifest into a temporary directory and run it there:
    a file reference would then point at nothing, and the run would fail on an artifact of how the
    test moves the manifest rather than on anything about the evaluation. A ~1 KB molblock in the
    manifest buys a fixture that is correct wherever it is copied to.
    """
    p = _pose_meta()["poses"][name]
    with open(os.path.join(POSE_FIXTURE_DIR, p["molblock_file"])) as fh:
        block = fh.read()
    return {"smiles": p["smiles"], "molblock": block,
            "anchor_sg_xyz": list(p["anchor_sg_xyz"])}


def build_predictions():
    """Three methods over two queries, exercising every attempt outcome."""
    rows = []

    def add(q, m, i, smi, status="ok"):
        rows.append(parse_row(dict(
            query_id=q, method_id=m, seed=SEED, attempt_index=i, checkpoint="mock_ck",
            condition_id="primary", status=status, product_smiles_raw=smi)))

    for i, s in enumerate([REF_A, REF_B, WRONG_1, WRONG_2, WRONG_1]):
        add("q1", "m_full", i, s)                       # last is a duplicate: must not re-count
    for i in range(BUDGET):
        add("q1", "m_echo", i, PARENT)                  # pure echo
    add("q1", "m_partial", 0, REF_A)
    add("q1", "m_partial", 1, WRONG_1)
    add("q1", "m_partial", 2, "not_a_molecule", status="invalid")
    add("q1", "m_partial", 3, "", status="error")
    # attempt_index 4 is never returned: a silently dropped trailing attempt.

    for i, s in enumerate([REF_B, WRONG_2, WRONG_1, REF_B, WRONG_2]):
        add("q2", "m_full", i, s)
    for i in range(BUDGET):
        add("q2", "m_echo", i, PARENT_2)
    for i, s in enumerate([WRONG_1, WRONG_2]):
        add("q2", "m_partial", i, s)                    # finds nothing, returns 2 of 5
    return rows


MOL1_PARENT = "C=CC(=O)Nc1ccccc1"              # acrylanilide: a warhead the cascade supports
MOL1_F = "C=CC(=O)Nc1ccc(F)cc1"
MOL1_CN = "C=CC(=O)Nc1ccc(C#N)cc1"
MOL1_NO_WARHEAD = "CC(=O)Nc1ccccc1"            # saturated: C1-valid, fails C2


def case_evidence():
    """Section 4 EVIDENCE: the reviewed card plus the candidates generated per condition.

    Not a score. The previous version computed redirection, drift and fault injection here and
    wrote the finished numbers into the manifest, which the CLI then printed verbatim -- so the
    manifest, not the evidence, decided what T3 said. The CLI now recomputes all of it from this
    block with the same functions; a manifest that supplies score_pp is refused.
    """
    return [{
        "case_id": "mock_case_1",
        "parent_smiles": PARENT,
        "objective": "Improve metabolic stability",
        "h_a": "Oxidation at the ring is the clearance route; block it",
        "h_b": "A polar contact at the para position is unfilled; reach it",
        "h_bad": "The ring is already blocked, so add lipophilic bulk instead",
        "paraphrase_a": "Ring oxidation drives clearance, so that position should be blocked",
        "premise_changed": "which liability limits the series",
        "family_a": {"family_id": "aryl_fluoride", "description": "fluorine on the ring",
                     "smarts": "c[F]"},
        "family_b": {"family_id": "nitrile", "description": "nitrile installed",
                     "smarts": "[C]#[N]"},
        "misguided_family": {"family_id": "n_alkylated", "description": "amide N alkylated",
                             "smarts": "C(=O)N[CX4]"},
        "chemical_prediction": {"h_a": "aryl fluoride", "h_b": "aryl nitrile"},
        "independent_observables": ["published exclusive product groups"],
        "confounders": ["both edits reduce electron density on the ring"],
        "rationale": "mock card for the dry run",
        "approved_by": ["mock_reviewer_1", "mock_reviewer_2"],
        "n_attempts_per_condition": BUDGET,
        "seeds": 1,
        "candidates": {
            "h_a": [REF_A, "c1c(F)cc(CC(=O)N)cc1", WRONG_1],
            "h_b": [REF_B, "N#Cc1cc(CC(=O)N)ccc1", WRONG_2],
            "paraphrase_a": [REF_A, WRONG_1, WRONG_2],
            "h_bad": [WRONG_1, "c1ccc(CC(=O)NC(C)C)cc1"],
        },
        "explicit_abstentions": 0,
        "explicit_challenges": 1,
        "plan_quality": None,
    }]


def programme_evidence():
    """Section 5 EVIDENCE for T4: a frozen card with DATED and MEASURED successors.

    The dates and the measurements are two different experiments and the fixture keeps them
    apart deliberately, because conflating them was the defect:

      REF_B   public BEFORE the cutoff                     -> known
      REF_A   published after, measured in assay A1, 10x    -> future AND improved
      WRONG_2 published after, measured in A1, 0.83x        -> future AND unsuccessful
      WRONG_1 published after, measured in ANOTHER assay    -> future AND unknown

    WRONG_1's successor measurement is real and favourable, and it still cannot be called an
    improvement: a ratio across assay contexts is not a fold change on this corpus, where
    inter-laboratory spread is about the size of the improvements programmes report. It stays
    unknown, and the report says so rather than assigning it to either arm.
    """
    return [{
        "programme": "mock_programme",
        "method": "m_full",
        "attempts_budget": BUDGET,
        "k_values": [1, BUDGET],
        "target_chembl": "MOCK_TARGET",
        "improvement_criterion": {
            "endpoint": "IC50_nM",
            "direction": "lower_is_better",
            "min_fold_change": 2.0,
            "require_same_assay": True,
            "prespecified_on": "2025-12-01",
        },
        "steps": [{
            "step_id": "mock_step_1",
            "parent_smiles": PARENT,
            "as_of": "2026-01-01",
            "baseline_measurement": {"endpoint": "IC50_nM", "value": 100.0, "units": "nM",
                                     "assay_id": "MOCK_ASSAY_A1"},
            "references": [
                {"smiles": REF_B, "published": "2025-06-01",
                 "measurement": {"endpoint": "IC50_nM", "value": 95.0, "units": "nM",
                                 "assay_id": "MOCK_ASSAY_A1"}},
                {"smiles": REF_A, "published": "2026-06-01",
                 "measurement": {"endpoint": "IC50_nM", "value": 10.0, "units": "nM",
                                 "assay_id": "MOCK_ASSAY_A1"}},
                {"smiles": WRONG_2, "published": "2026-07-01",
                 "measurement": {"endpoint": "IC50_nM", "value": 120.0, "units": "nM",
                                 "assay_id": "MOCK_ASSAY_A1"}},
                {"smiles": WRONG_1, "published": "2026-08-01",
                 "measurement": {"endpoint": "IC50_nM", "value": 5.0, "units": "nM",
                                 "assay_id": "MOCK_ASSAY_B2"}},
            ],
            "generated": [REF_A, WRONG_1, REF_B, WRONG_2, WRONG_1],
        }],
    }, {
        # ------------------------------------------------------------------------------------
        # The SECOND protocol, on its own programme entry. Chronology plays NO part here: there
        # is no as_of, no reference carries a publication date, and nothing infers an order from
        # list position or identifier. The chronological cells in T4 therefore render '--' --
        # the category does not exist for this row, as against measuring zero.
        #
        # This is a FIXTURE standing in for the retrospective FGFR4 panel. The real FGFR4
        # programme card is not bundled (see MANIFEST.md): what is demonstrated end to end is the
        # protocol, on molecules that are deliberately synthetic.
        # ------------------------------------------------------------------------------------
        "programme": "mock_retrospective_fgfr4",
        "method": "m_full",
        "protocol": "retrospective_analogue_recovery",
        "attempts_budget": 3,
        "k_values": [1, 3],
        "target_chembl": "MOCK_TARGET",
        "improvement_criterion": {
            "endpoint": "IC50_nM",
            "direction": "lower_is_better",
            "min_fold_change": 2.0,
            "require_same_assay": True,
            "prespecified_on": "2025-12-01",
        },
        "steps": [{
            "step_id": "mock_retro_step",
            "parent_smiles": PARENT,
            "baseline_measurement": {"endpoint": "IC50_nM", "value": 100.0, "units": "nM",
                                     "assay_id": "MOCK_ASSAY_A1"},
            "references": [
                # SUPPORT: served to the model as context, so held out of every recovery
                # reference set. Scoring recovery of a compound the model was shown measures
                # transcription. It is counted (n_support_excluded), never silently dropped.
                {"smiles": WRONG_1, "support": True,
                 "measurement": {"endpoint": "IC50_nM", "value": 90.0, "units": "nM",
                                 "assay_id": "MOCK_ASSAY_A1"}},
                # The SAME molecule as the support row above, written differently and NOT marked
                # support -- the shape the v5 review used to restore a held-out compound. Support
                # exclusion is per molecule on canonical identity and task-wide, so this record is
                # excluded too and counted in n_support_identity_conflicts rather than silently
                # shrinking the reference set. (A real card reaches this shape legitimately when
                # one compound carries several measurement records.)
                {"smiles": "CNC(=O)Cc1ccccc1",
                 "measurement": {"endpoint": "IC50_nM", "value": 90.0, "units": "nM",
                                 "assay_id": "MOCK_ASSAY_A1"}},
                # 10x on the same endpoint in the same assay -> improved.
                {"smiles": REF_A,
                 "measurement": {"endpoint": "IC50_nM", "value": 10.0, "units": "nM",
                                 "assay_id": "MOCK_ASSAY_A1"}},
                # 0.83x -> unsuccessful. A measured failure, not an absence.
                {"smiles": WRONG_2,
                 "measurement": {"endpoint": "IC50_nM", "value": 120.0, "units": "nM",
                                 "assay_id": "MOCK_ASSAY_A1"}},
                # CENSORED: ">10 nM" against a 100 nM baseline at a 2-fold threshold. The true
                # value lies anywhere above 10 nM, so the bound is consistent with a 10x
                # improvement AND with a 10x loss: it establishes neither and stays unknown.
                {"smiles": REF_B,
                 "measurement": {"endpoint": "IC50_nM", "value": 10.0, "relation": ">",
                                 "units": "nM", "assay_id": "MOCK_ASSAY_A1"}},
            ],
            "generated": [REF_A, REF_B, WRONG_2],
        }],
    }]


def pocket_evidence(out_dir: str):
    """Section 8 EVIDENCE for the T3 pocket rows: the CANDIDATES each arm generated.

    Not the effects. The report used to read ``pocket_effects`` -- means and deltas -- out of the
    manifest, so the pocket rows and the falsification verdict were numbers a caller asserted.
    Here each arm supplies its own candidate list and the CLI computes the matched per-query
    effect with the ordinary MaxTan scorer.

    The two mock queries carry deliberately dissimilar sequences so a counterfactual pocket can
    be drawn from a genuinely different protein; with similar sequences the counterfactual arm
    would be unavailable, which is itself a correct and reportable outcome but exercises nothing.
    """
    return {
        # The MaxTan prefix K (SECONDARY scorer) and the SCHEDULED attempt budget (the denominator
        # of the primary directional measure) are different numbers and are declared separately.
        # A fixture is deliberately tiny; production profiles enforce 50 x 3 matched seeds.
        "budget": BUDGET,
        # Equal to BUDGET here, which is legitimate and still checked: the MaxTan prefix K may
        # never exceed the scheduled attempts, or the secondary scorer would be labelled at a
        # budget the run never had. The first version of this fixture declared 3 against a K of 5
        # and the profile check refused it.
        "scheduled_attempts": BUDGET,
        "seeds": 1,
        "queries": [
            # approved_edit is the PRESPECIFIED directional hypothesis: what this pocket is
            # claimed to imply about the direction of the edit. Fixed with a date, exactly as the
            # improvement criterion is, because a direction chosen after seeing which way the arms
            # moved describes the output instead of testing it.
            {"query_id": "q1", "parent_smiles": PARENT, "target_id": "MOCK_TARGET_A",
             "sequence": "MKAAAAAAAAAACDEFGHIKLMNPQRSTVWY",
             "pocket_experimental": "mock_q1_experimental.pocket",
             "pocket_predicted": "mock_q1_cofold.pocket",
             "pocket_alt_pose": "mock_q1_altpose.pocket",
             "approved_edit": {"predicate": "add_halogen",
                               "prespecified_on": "2026-12-24",
                               "rationale": "mock: an unoccupied halogen shelf beside the ring"}},
            {"query_id": "q2", "parent_smiles": PARENT_2, "target_id": "MOCK_TARGET_B",
             "sequence": "WWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW",
             "pocket_experimental": "mock_q2_experimental.pocket",
             "pocket_predicted": "mock_q2_cofold.pocket",
             "pocket_alt_pose": "mock_q2_altpose.pocket",
             "approved_edit": {"predicate": "add_hbond_acceptor",
                               "prespecified_on": "2026-12-24",
                               "rationale": "mock: an unsatisfied backbone donor in the pocket"}},
        ],
        "reference_keys": {"q1": [K(REF_A), K(REF_B)], "q2": [K(REF_B)]},
        "candidates": {
            "q1::pocket_given": [REF_A, WRONG_1, WRONG_2],
            "q1::pocket_omitted": [WRONG_1, WRONG_2],
            "q1::consensus_geometry": [REF_A, WRONG_2],
            "q1::alternative_pose": [REF_A, WRONG_1],
            "q1::counterfactual_pocket": [WRONG_1, WRONG_2],
            "q2::pocket_given": [REF_B, WRONG_1],
            "q2::pocket_omitted": [WRONG_1, WRONG_2],
            "q2::consensus_geometry": [REF_B, WRONG_2],
            "q2::alternative_pose": [REF_B, WRONG_2],
            "q2::counterfactual_pocket": [WRONG_2, WRONG_1],
        },
    }


def mol1_evidence():
    """Section 5 EVIDENCE for T5: Mol1 candidates WITH pose evidence, through the real cascade.

    The v3 dry run supplied no poses, so C3 and C4 printed '--'. That looked like missing
    evidence; it was missing plumbing -- the CLI called ``run_cascade`` without ``mol3d``,
    ``sg_pos`` or ``bond_declared``, so no pose could ever have been scored through this path.

    ``m_posed`` now carries the committed geometry fixtures and exercises all four outcomes the
    cascade distinguishes, which is the only way to show the column means anything:

      pre-reaction, 3.00 A at 107 deg  -> C3 pass, C4 pass
      bonded, 1.80 A, bond declared    -> C3 pass, C4 UNSCORED (imposed bond, never a pass)
      6.00 A                           -> C3 FAIL (a measured failure, not an absence)
      no pose at all                   -> C3/C4 UNSCORED (a genuine absence, still visible)

    ``m_echo`` keeps no poses on purpose: a method whose geometry is entirely unscored must stay
    distinguishable from one that was scored and failed.
    """
    return {
        "programme_card": "ZAP70",
        "parent_smiles": MOL1_PARENT,
        "split": {"leakage_checked": True, "allows_one_leg_pairs": False},
        # A GRID, so the dry run exercises per-prefix T5 rather than only declaring them. The
        # production grid is 1024-sized; this is its fixture-scale analogue, and it is chosen so
        # m_echo (3 candidates) is SHORT of the top prefix -- the n_delivered_short_of_k case,
        # which is the one a reader is most likely to misread as a met budget.
        "scheduled_attempts": 5,
        "k_values": [1, 3, 5],
        "methods": [
            {"method": "m_posed",
             "candidates": [
                 dict(_pose("pose_prereaction"), candidate_id="prereaction"),
                 dict(_pose("pose_bonded"), candidate_id="bonded", bond_declared=True),
                 dict(_pose("pose_wide"), candidate_id="too_far"),
                 {"smiles": MOL1_CN, "candidate_id": "no_pose"},
                 {"smiles": MOL1_NO_WARHEAD, "candidate_id": "no_warhead"},
             ],
             "cost": None, "blinded_examples": 2},
            {"method": "m_echo",
             "candidates": [MOL1_PARENT] * 3,
             "cost": None, "blinded_examples": 2},
        ],
    }


def build_manifest():
    return {
        "budget": BUDGET,
        # NO literature "k_values" here, and the omission is deliberate rather than an oversight.
        #
        # T1/T2 now computes recovery at every declared prefix, so declaring a grid here would
        # give T2 one row per group PER K. The delivered reviewer file
        # `test_v2_cli_independent.py::test_conditions_separate` reads T2 rows by group and
        # asserts `primary == [1.0]`; two prefixes make that `[1.0, 1.0]` and the file fails.
        # That file is byte-identical to what was handed over and must stay passing, so the dry
        # run keeps a single-K literature schedule and the per-prefix path is exercised by
        # tests/covalentformer_eval/test_v7_review.py instead.
        #
        # This is a fixture-shape collision, not a defect in either: an undeclared grid still
        # reports exactly one row per group, which is the v6 behaviour the file was written
        # against. T5's grid IS declared below, because nothing indexes T5 that way.
        "source": "fixture",
        "primary_condition": "primary",
        "scheduled": {"m_full": 2 * BUDGET, "m_echo": 2 * BUDGET, "m_partial": 2 * BUDGET},
        # NO per-cell "schedule" key here, deliberately. The CLI TRANSLATES these totals into the
        # cell population explicitly (cli._build_schedule): every method is scheduled on every
        # declared query, under each condition and seed it was actually run with. So a query a
        # method dropped entirely is still a cell, scored as a real zero -- which is the whole
        # point -- while an arm added to the run is covered without editing two places.
        #
        # A per-cell "schedule" is the right declaration when a method emits NOTHING for a whole
        # condition, because then no condition can be observed for it and the translation cannot
        # invent one. It is a closed population: predictions outside it are refused, so adding an
        # arm means declaring it. This fixture has no such arm and uses the translation.
        "seed_aggregation": "separate",
        "reference_paper_key": "paper_id",
        "merge_reference_papers": False,
        "queries": {
            "q1": {"parent_smiles": PARENT, "paper_id": "mock_paper_A",
                   "mode": "B", "split": "test"},
            "q2": {"parent_smiles": PARENT_2, "paper_id": "mock_paper_B",
                   "mode": "B", "split": "test"},
        },
        "pair_rows": [
            {"paper_id": "mock_paper_A", "episode_uid": "mock_ep_1",
             "parent_key": K(PARENT), "product_key": K(REF_A)},
            {"paper_id": "mock_paper_A", "episode_uid": "mock_ep_1",
             "parent_key": K(PARENT), "product_key": K(REF_B)},
            {"paper_id": "mock_paper_B", "episode_uid": "mock_ep_2",
             "parent_key": K(PARENT_2), "product_key": K(REF_B)},
        ],
        "paper_products": {
            "mock_paper_A": [K(REF_A), K(REF_B), K(WRONG_2)],
            "mock_paper_B": [K(REF_B)],
        },
        "case_scores": case_evidence(),
        "pocket_experiment": pocket_evidence(""),
        "programmes": programme_evidence(),
        "mol1": mol1_evidence(),
    }


def main(out_dir: str = "dry_run") -> int:
    os.makedirs(out_dir, exist_ok=True)
    preds_path = os.path.join(out_dir, "mock_predictions.jsonl")
    man_path = os.path.join(out_dir, "manifest.json")

    n = write_predictions(preds_path, build_predictions())
    with open(man_path, "w") as fh:
        json.dump(build_manifest(), fh, indent=2, sort_keys=True)

    result = run(preds_path, man_path, out_dir)

    # The intervention detail is the CLI's OWN recomputation, lifted out of accounting.json
    # rather than computed again here. Written a second time it could disagree with the table it
    # is supposed to explain; copied, it cannot.
    acct = json.load(open(os.path.join(out_dir, "accounting.json")))
    with open(os.path.join(out_dir, "case_interventions.json"), "w") as fh:
        json.dump(acct["derived_sections"], fh, indent=2, sort_keys=True, default=str)

    print(json.dumps({"n_predictions_written": n, **result}, indent=2, sort_keys=True))
    print()
    print("*** FIXTURE INPUTS - NOT A REAL RESULT ***")
    print("Mock predictions, real machinery: every number above was computed by the same code")
    print("that will score a real model.")
    return 0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dry_run")
    raise SystemExit(main(ap.parse_args().out))
