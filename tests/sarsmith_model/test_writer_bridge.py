"""The writer boundary, the accounting, the scoring replay and the multi-reference report.

EVERYTHING HERE RUNS ON A DETERMINISTIC FAKE GENERATOR. It tests the parse/write/score plumbing
and nothing else: **no number produced under a fake backend is a result about any model.** The
backends declare ``is_stand_in = True``, which forces every manifest built from them to
``source: fixture``, so the stamp does not rely on anyone remembering to set it.

What IS tested for real is the integration with the committed evaluator -- the actual
``PredictionStream``, the actual ``sarsmith_eval.cli.run``, the actual reference-set join.
The import locations and the revision are asserted from a fresh process rather than trusted from
a filename, which is what the execution order asks for.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

from sarsmith_model.inference import (Attempt, GenerationRun, METHODS, PromptRenderer,
                                           Query, RunConfig, SeedScriptedBackend,
                                           ST_PLAN_MALFORMED, ST_UNPARSEABLE_OUTPUT,
                                           ST_UNTAGGED_VALID_SMILES, accounting, infer,
                                           run_method)
from sarsmith_model.writer_bridge import (AMBIGUOUS, BridgeError, LOSSY_MAPPINGS_V93,
                                                NO_REFERENCE, PACKAGE_STATUS_FAILED_PLAN,
                                                SINGLE_ANSWER,
                                                assert_no_held_out_programme_in_prompts,
                                                NATIVE_TO_CONTRACT_V93, attempt_to_stream_row,
                                                merge_manifests, multi_reference_report,
                                                prefix_stability, score, to_contract_status,
                                                write_run)
from sarsmith_eval.baselines.lm.decoding import STAND_IN_DECODING

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")

class _ArchiveContext:
    """Lazy, point-of-use loader for the declaration-keyed skip.

    Loaded BY PATH, because `packaging` is an installed PyPI distribution that wins the
    dotted import. Loaded LAZILY because the module-level form hard-failed at COLLECTION
    in the training owner's simulated-archive run, taking all 49 tests in their file down
    instead of the two that read it -- a helper for deciding whether two tests may skip
    should not be able to delete a file's whole suite.
    """

    _mod = None

    def _load(self):
        if _ArchiveContext._mod is None:
            import importlib.util as ilu
            p = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.realpath(__file__)))), 'packaging', 'archive_context.py')
            spec = ilu.spec_from_file_location('_sarsmith_archive_context', p)
            if spec is None or spec.loader is None:
                raise RuntimeError('archive_context.py not loadable at %s' % p)
            mod = ilu.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _ArchiveContext._mod = mod
        return _ArchiveContext._mod

    def skip_reason(self, path, start=None):
        return self._load().skip_reason(path, start)

    def unverified_here(self, guarantee, verified_in):
        return self._load().unverified_here(guarantee, verified_in)


_AC = _ArchiveContext()

QUERIES = os.path.join(FIXTURES, "dev_queries.jsonl")
ORACLE = os.path.join(FIXTURES, "oracle_plans.jsonl")
REFERENCE_MANIFEST = os.path.join(FIXTURES, "dev_reference_manifest.json")

PLAN_POOL = ["<hypothesis>the back pocket is open</hypothesis><strategy>add a lipophile</strategy>",
             "<hypothesis>pKa drives the liability</hypothesis><strategy>fluorinate</strategy>",
             "no tags whatsoever"]
PRODUCT_POOL = [
    "<product>CCOc1ccc(cc1)C(=O)Nc1ccc(F)cc1</product>",
    "<product>COc1cccc(NC(=O)c2ccc(F)cc2)c1</product>",
    "<product>C1CC1Oc1ccc2ncccc2c1</product>",
    "<product>CCN</product>",
    "<product>not-a-molecule(((</product>",
]
POOL = {"M1": PRODUCT_POOL, "M2": [p.replace("<product>", "<hypothesis>h</hypothesis>"
                                             "<strategy>s</strategy><product>")
                                   for p in PRODUCT_POOL],
        "M3-R": PLAN_POOL, "M3-M": PRODUCT_POOL}


def _cfg(tmp_path, **kw):
    d = dict(run_id="test-run", methods=["M1", "M3"], queries_path=QUERIES,
             out_dir=str(tmp_path / "run"),
             backend={"kind": "seed_scripted", "by_task": POOL},
             decoding="stand_in", budget=10, n_plans=5, n_products=2,
             root_seed=20261222, condition_id="p0_none", pocket_mode="none",
             parse_policy={"_default": "strict_tags"}, k_values=[1, 5, 10],
             source="fixture")
    d.update(kw)
    return RunConfig(**d)


# ---------------------------------------------------------------------------------------------
# The evaluator we integrate with, verified from a fresh process
# ---------------------------------------------------------------------------------------------

def test_the_evaluator_import_locations_are_what_we_think_from_a_fresh_process():
    """Resolved module paths and the pinned revision, printed by a SEPARATE interpreter.

    The execution order says to verify actual import locations and revisions from a fresh
    process and not to trust a filename. A module already imported in this test session could
    have come from anywhere.
    """
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    out = subprocess.run(
        ["python", "-c",
         "import sarsmith_eval.io.predictions as p, sarsmith_eval.cli as c, "
         "sarsmith_eval.baselines.writers as w, sarsmith_eval.profiles as f;"
         "print(p.__file__);print(c.__file__);print(w.__file__);print(f.__file__);"
         "print(hasattr(p,'assert_one_checkpoint_per_method'));print(hasattr(c,'run'))"],
        cwd=root, env=dict(os.environ, PYTHONPATH=os.path.join(root, "src")),
        capture_output=True, text=True, check=True)
    lines = out.stdout.strip().splitlines()
    for path in lines[:4]:
        assert os.path.abspath(path).startswith(os.path.join(root, "src", "sarsmith_eval")), (
            f"the evaluator resolved to {path}, outside this checkout")
    assert lines[4] == "True", "assert_one_checkpoint_per_method is not where we import it from"
    assert lines[5] == "True"

    # The revision check needs a repository. An extracted review archive has no .git, and the
    # acceptance criteria require this suite to run from a clean extraction, so there it SKIPS
    # with a named reason rather than failing. Everything above runs in both places and is the
    # substance of the test; only provenance of the pinned revision is unavailable in a package.
    if not os.path.isdir(os.path.join(root, ".git")):
        pytest.skip("no git repository in an extracted archive; the pinned evaluator revision "
                    "cannot be checked here, only in the checkout. The import-location "
                    "assertions above this point ran normally.")
    rev = subprocess.run(["git", "cat-file", "-t",
                          "bfdbd1ad7b0c57d67d31192625be0e3e84027a84"],
                         cwd=root, capture_output=True, text=True)
    assert rev.returncode == 0 and rev.stdout.strip() == "commit", (
        "the evaluator of record bfdbd1ad is not a commit in this repository")


# ---------------------------------------------------------------------------------------------
# Status mapping
# ---------------------------------------------------------------------------------------------

def test_every_native_status_we_emit_has_a_declared_mapping():
    from sarsmith_model import inference as inf
    emitted = {getattr(inf, n) for n in dir(inf) if n.startswith("ST_")}
    assert emitted == set(NATIVE_TO_CONTRACT_V93), (
        f"undeclared: {emitted - set(NATIVE_TO_CONTRACT_V93)}")
    from sarsmith_eval.io.predictions import VALID_STATUS
    assert set(NATIVE_TO_CONTRACT_V93.values()) <= VALID_STATUS


def test_an_unknown_status_raises_rather_than_defaulting():
    with pytest.raises(BridgeError, match="no declared mapping"):
        to_contract_status("something_new")


def test_the_lossy_mappings_say_what_they_cost():
    assert ST_PLAN_MALFORMED in LOSSY_MAPPINGS_V93
    to, cost = LOSSY_MAPPINGS_V93[ST_PLAN_MALFORMED]
    assert to == "error" and "no generation call" in cost


def test_a_structure_never_rides_on_a_non_ok_row(tmp_path):
    """The contract treats status as authoritative; the writer must not hand it a loophole."""
    from sarsmith_model.inference import Attempt
    a = Attempt(query_id="Q1", method_id="M1", checkpoint="ck", condition_id="c", seed=1,
                attempt_index=0, status="unparseable_smiles",
                product_smiles_raw="CCO", raw_text="<product>CCO</product>")
    row = attempt_to_stream_row(a)
    assert row["status"] == "invalid"
    from sarsmith_eval.baselines.writers import PredictionStream
    s = PredictionStream("M1", "ck", "c", 1, budget=1)
    s.add(row)
    written = s._rows[0]
    assert "product_smiles_raw" not in written, (
        "a molecule rode on a row the method itself declared invalid")


def test_an_evidence_field_on_an_attempt_is_refused(tmp_path):
    from sarsmith_eval.baselines.writers import PredictionStream
    from sarsmith_eval.io.predictions import PredictionContractError
    s = PredictionStream("M1", "ck", "c", 1, budget=1)
    with pytest.raises(PredictionContractError):
        s.add({"query_id": "Q1", "attempt_index": 0, "status": "ok",
               "product_smiles_raw": "CCO", "value_after": 7.2})


# ---------------------------------------------------------------------------------------------
# Writing a run
# ---------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def written(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("wb")
    return infer(_cfg(tmp)), tmp


def test_the_run_writes_four_separate_artifacts(written):
    res, _ = written
    for key in ("predictions_path", "raw_log_path", "traces_path", "plans_path",
                "accounting_path", "manifest_skeleton_path"):
        assert os.path.exists(res[key]), key
    assert res["n_predictions"] == 2 * 4 * 10        # 2 methods x 4 queries x K=10


def test_the_prediction_rows_carry_no_prompts_or_raw_text(written):
    res, _ = written
    allowed = {"query_id", "method_id", "checkpoint", "condition_id", "seed", "attempt_index",
               "status", "product_smiles_raw", "supplied_text_id", "generated_objective",
               "generated_hypothesis", "generated_strategy", "tokens", "runtime"}
    for line in open(res["predictions_path"]):
        row = json.loads(line)
        extra = set(row) - allowed
        assert not extra, f"prediction row carries {extra}"


def test_the_trace_keeps_everything_the_contract_drops(written):
    res, _ = written
    traces = [json.loads(l) for l in open(res["traces_path"])]
    assert len(traces) == res["n_predictions"]
    chain = [t for t in traces if t["method_id"] == "M3"]
    for t in chain:
        assert t["plan_id"] and t["plan_rng_seed"] and t["product_rng_seed"]
        assert t["product_slot_in_plan"] is not None
        assert t["parse_policy"] == "strict_tags"
        assert "attempt_uid" in t
    # The native status survives even where the contract collapsed it.
    assert {t["status"] for t in traces} - {"ok"}, "no failures at all: this proved nothing"


def test_the_raw_log_is_keyed_by_attempt_uid_and_holds_the_generations(written):
    res, _ = written
    raws = [json.loads(l) for l in open(res["raw_log_path"])]
    assert raws and all("attempt_uid" in r and "native_status" in r for r in raws)
    assert any(r.get("raw_text") for r in raws)


def test_accounting_reports_every_quantity_the_order_names(written):
    res, _ = written
    acct = json.load(open(res["accounting_path"]))
    required = ("attempts_scheduled", "attempts_returned", "valid_fraction", "n_parent_copies",
                "distinct_non_parent_yield", "repeated_plan_rate", "mean_repeated_product_rate",
                "mean_top1_frequency", "n_malformed_plans", "failed_downstream_slots",
                "planner_product_disclosure_rate", "total_generated_tokens",
                "plan_generated_tokens", "product_generated_tokens")
    for m in ("M1", "M3"):
        for k in required:
            assert k in acct[m], f"{m} accounting is missing {k}"
        assert acct[m]["attempts_scheduled"] == 40
        assert acct[m]["attempts_returned"] == 40
        assert acct[m]["attempts_missing"] == 0
    assert acct["M3"]["shape"] == [5, 2]
    assert acct["M3"]["n_plan_calls"] == 20
    assert acct["M1"]["n_plan_calls"] == 0, "a direct method reported plan calls"


def test_rates_use_the_scheduled_budget_not_what_came_back(written):
    res, _ = written
    acct = json.load(open(res["accounting_path"]))
    for m in ("M1", "M3"):
        a = acct[m]
        n_ok_with_product = sum(
            1 for l in open(res["traces_path"])
            if (lambda t: t["method_id"] == m and t.get("product_smiles_raw"))(json.loads(l)))
        assert a["valid_fraction"] == pytest.approx(
            n_ok_with_product / a["attempts_scheduled"], abs=1e-6)


def test_the_plan_handoff_artifacts_are_written_per_plan(written):
    res, _ = written
    assert res["n_plan_handoff_artifacts"] >= 1
    files = sorted(os.listdir(res["plan_handoff_dir"]))
    assert files and all(f.startswith("M3.") for f in files)
    d = json.load(open(os.path.join(res["plan_handoff_dir"], files[0])))
    for k in ("decoded_plan_raw", "parsed_hypothesis", "parsed_strategy",
              "escaped_hypothesis", "m_prompt_serialized", "m_prompt_body"):
        assert k in d, k


def test_the_generation_manifest_carries_no_references(written):
    res, _ = written
    man = json.load(open(res["manifest_skeleton_path"]))
    assert man["pair_rows"] == []
    assert "references_note" in man["generation_record"]
    assert man["generation_record"]["status_mapping"]["table"] == NATIVE_TO_CONTRACT_V93


def test_a_stand_in_backend_forces_the_source_stamp_to_fixture(tmp_path):
    """Declaring ``real`` over a fake generator cannot survive the writer."""
    res = infer(_cfg(tmp_path, source="real", out_dir=str(tmp_path / "forced")))
    assert res["source"] == "fixture" and res["source_forced_to_fixture"] is True
    man = json.load(open(res["manifest_skeleton_path"]))
    assert man["generation_record"]["source_forced_reason"]


def test_a_short_stream_is_refused_rather_than_padded(tmp_path):
    """A method that lost attempts must report as a crashed run, not a smaller one."""
    cfg = _cfg(tmp_path, methods=["M1"], out_dir=str(tmp_path / "short"))
    be = SeedScriptedBackend({"M1": PRODUCT_POOL})
    r = PromptRenderer(None, pocket_mode="none")
    from sarsmith_model.inference import load_queries
    qs = load_queries(QUERIES)
    run = run_method(be, qs, "M1", cfg, renderer=r, decoding=STAND_IN_DECODING)
    run.attempts.pop()                                          # simulate a lost attempt
    with pytest.raises(BridgeError, match="did not emit"):
        write_run([run], qs, cfg)


# ---------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------

def test_one_stored_stream_scores_at_every_prefix(written, tmp_path):
    """T1/T2 at k=1, 5, 10 from ONE prediction file. Nothing is regenerated per K."""
    res, _ = written
    out = tmp_path / "scored"
    sc = score(res["predictions_path"], REFERENCE_MANIFEST, str(out),
               generation_manifest_path=res["manifest_skeleton_path"])
    assert sc["k_values"] == [1, 5, 10]
    assert sc["single_stream"] is True
    assert set(sc["tables"]) >= {"T0", "T1", "T2"}
    assert sc["all_accounted_for"] is True
    report = json.load(open(sc["report_json"]))
    t2 = next(t for t in report["tables"] if t["table_id"] == "T2")
    ks = sorted({r["k"] for r in t2["rows"]})
    assert ks == [1, 5, 10], f"T2 did not report every prefix: {ks}"


def test_hit_at_k_is_nested_in_k(written, tmp_path):
    """A hit at a smaller K must be a hit at every larger one, by construction."""
    res, _ = written
    sc = score(res["predictions_path"], REFERENCE_MANIFEST, str(tmp_path / "nested"),
               generation_manifest_path=res["manifest_skeleton_path"])
    report = json.load(open(sc["report_json"]))
    t2 = next(t for t in report["tables"] if t["table_id"] == "T2")
    by_method = {}
    for r in t2["rows"]:
        by_method.setdefault(r["method"], {})[r["k"]] = r["hit_direct"]
    for method, at_k in by_method.items():
        vals = [at_k[k] for k in sorted(at_k)]
        nums = [float(v) for v in vals if v not in (None, "--")]
        assert nums == sorted(nums), f"{method} Hit@K is not monotone in K: {vals}"


def test_the_shipped_real_config_matches_the_production_profile():
    """The dev profile we hand the training owner is the one the evaluator will accept.

    50 scheduled attempts with prefixes 1/10/50 for 'literature', and the chain shape multiplies
    out to exactly the budget. Checked against the evaluator's own ``check_profile``, so a drift
    in either place fails here rather than at the end of a GPU run.
    """
    from sarsmith_eval.profiles import PRODUCTION, check_profile
    cfg = json.load(open(os.path.join(FIXTURES, "example_real_run_config.json")))
    assert cfg["budget"] == cfg["n_plans"] * cfg["n_products"] == 50
    assert cfg["source"] == "real"
    got = check_profile("literature", cfg["budget"], cfg["k_values"], profile=PRODUCTION)
    assert got["prefixes_checked"] == [1, 10, 50] and got["prefixes_pinned"] is True


def test_the_shipped_fixture_config_runs(tmp_path):
    """The command in the runbook, executed, not described."""
    cfg = RunConfig.load(os.path.join(FIXTURES, "example_run_config.json"))
    cfg.out_dir = str(tmp_path / "example")
    res = infer(cfg)
    assert res["n_predictions"] == 6 * 4 * 50
    assert res["source"] == "fixture" and res["any_stand_in"] is True
    acct = json.load(open(res["accounting_path"]))
    assert acct["M3"]["shape"] == [5, 10]
    assert acct["M3-M-supplied"]["supplied_reasoning_disclosure"]["n"] == 4
    assert acct["M3-M-supplied"]["policy_disclosure"].startswith("DIAGNOSTIC")


def test_scoring_without_a_schedule_is_refused(written, tmp_path):
    """The denominator is what was ASKED for. It is never derived from what came back."""
    res, _ = written
    man = json.load(open(REFERENCE_MANIFEST))
    man.pop("scheduled", None)
    man.pop("schedule", None)
    p = tmp_path / "noschedule.json"
    p.write_text(json.dumps(man))
    preds = tmp_path / "preds.jsonl"
    preds.write_text(open(res["predictions_path"]).read())      # no sibling run record
    with pytest.raises(BridgeError, match="denominator is what the run was ASKED for"):
        score(str(preds), str(p), str(tmp_path / "out"))


def test_a_stale_reference_manifest_is_caught_not_scored(written):
    ref = json.load(open(REFERENCE_MANIFEST))
    gen = json.load(open(written[0]["manifest_skeleton_path"]))
    ref["queries"]["Q1"]["parent_smiles"] = "CCCCCCCC"
    with pytest.raises(BridgeError, match="different queries"):
        merge_manifests(ref, gen)


def test_a_query_with_no_reference_set_is_a_join_failure_not_an_unavailable(written):
    ref = json.load(open(REFERENCE_MANIFEST))
    gen = json.load(open(written[0]["manifest_skeleton_path"]))
    ref["queries"].pop("Q4")
    with pytest.raises(BridgeError, match="does not declare"):
        merge_manifests(ref, gen)


def test_the_merge_takes_the_stricter_source_stamp(written):
    ref = json.load(open(REFERENCE_MANIFEST))
    gen = json.load(open(written[0]["manifest_skeleton_path"]))
    ref["source"] = "real"
    gen["source"] = "fixture"
    m = merge_manifests(ref, gen)
    assert m["source"] == "fixture" and m["profile"] == "fixture"
    assert m["_manifest_merge"]["resolved_source"] == "fixture"


# ---------------------------------------------------------------------------------------------
# Multi-reference
# ---------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mref(written):
    res, _ = written
    ref = json.load(open(REFERENCE_MANIFEST))
    gen = json.load(open(res["manifest_skeleton_path"]))
    return multi_reference_report(res["predictions_path"], merge_manifests(ref, gen),
                                  k_values=(1, 5, 10))


def test_single_answer_and_ambiguous_groups_are_separate_rows(mref):
    groups = {a["group"] for a in mref["aggregates"]}
    assert {"single_answer", "ambiguous", "all"} <= groups
    for a in mref["aggregates"]:
        if a["group"] == "single_answer":
            assert all(r["n_reference_D"] == 1 for r in mref["per_query"]
                       if r["group"] == "single_answer")
        if a["group"] == "ambiguous":
            assert all(r["n_reference_D"] >= 2 for r in mref["per_query"]
                       if r["group"] == "ambiguous")
    # The fixture genuinely contains both, otherwise the separation proves nothing.
    assert {r["group"] for r in mref["per_query"]} >= {"single_answer", "ambiguous"}


def test_both_aggregations_are_reported_and_can_differ(mref):
    rows = [a for a in mref["aggregates"] if a["group"] == "all" and a["k"] == 10]
    assert rows
    for a in rows:
        assert "query_weighted_hit_D" in a and "paper_level_hit_D" in a
        assert a["n_papers"] == 3 and a["n_queries"] == 4
    assert any(a["query_weighted_hit_D"] != a["paper_level_hit_D"] for a in rows), (
        "the two aggregations were identical on this fixture, so neither was exercised")


def test_the_paper_level_interval_resamples_papers(mref):
    rows = [a for a in mref["aggregates"]
            if a["group"] == "all" and a.get("paper_level_hit_D_ci95")]
    assert rows, "no clustered interval was computed"
    for a in rows:
        lo, hi = a["paper_level_hit_D_ci95"]
        assert 0.0 <= lo <= hi <= 1.0


def test_unique_entropy_and_concentration_are_reported_per_query(mref):
    for r in mref["per_query"]:
        for k in ("n_unique", "unique_fraction", "entropy_bits", "top1_share"):
            assert k in r
        if r["n_valid_non_parent"]:
            assert r["entropy_bits"] is not None and r["top1_share"] is not None
            assert 0.0 <= r["top1_share"] <= 1.0


def test_no_member_of_a_reference_set_is_singled_out(mref):
    """Recall is over the whole set; a hit is membership, not a match to one chosen answer."""
    amb = [r for r in mref["per_query"] if r["group"] == "ambiguous" and r["hit_D"] == 1]
    assert amb, "no ambiguous hit in the fixture, so this proved nothing"
    for r in amb:
        assert r["recall_D"] <= 1.0
        assert r["recall_D"] == pytest.approx(round(r["recall_D"], 6))
        assert r["n_reference_D"] >= 2


# ---------------------------------------------------------------------------------------------
# Prefix stability over the written streams
# ---------------------------------------------------------------------------------------------

def test_prefix_stability_holds_for_the_direct_arm_over_written_streams(tmp_path):
    a = infer(_cfg(tmp_path, methods=["M1"], budget=10, n_plans=5, n_products=2,
                   out_dir=str(tmp_path / "k10")))
    b = infer(_cfg(tmp_path, methods=["M1"], budget=4, n_plans=2, n_products=2,
                   out_dir=str(tmp_path / "k4")))
    rows_a = [json.loads(l) for l in open(a["predictions_path"]) if '"Q1"' in l]
    rows_b = [json.loads(l) for l in open(b["predictions_path"]) if '"Q1"' in l]
    st = prefix_stability(rows_a, rows_b, 4)
    assert st["stable"] is True, st


def test_prefix_stability_fails_loudly_when_n_plans_changes(tmp_path):
    """The honest negative, over actual written streams rather than in the abstract."""
    a = infer(_cfg(tmp_path, methods=["M3"], budget=10, n_plans=5, n_products=2,
                   out_dir=str(tmp_path / "c52")))
    b = infer(_cfg(tmp_path, methods=["M3"], budget=10, n_plans=2, n_products=5,
                   out_dir=str(tmp_path / "c25")))
    rows_a = [json.loads(l) for l in open(a["predictions_path"]) if '"Q1"' in l]
    rows_b = [json.loads(l) for l in open(b["predictions_path"]) if '"Q1"' in l]
    st = prefix_stability(rows_a, rows_b, 4)
    assert st["stable"] is False, (
        "two chain shapes with different n_plans produced the same prefix; either the slot map "
        "or the seed derivation is not doing what the comment says")


# ---------------------------------------------------------------------------------------------
# The checkpoint map, and the negative control the execution order asks for
# ---------------------------------------------------------------------------------------------

def test_the_per_method_checkpoint_map_is_one_checkpoint_per_method(written):
    from sarsmith_eval.io.predictions import (assert_one_checkpoint_per_method,
                                                    load_predictions)
    preds = load_predictions(written[0]["predictions_path"])
    ck = assert_one_checkpoint_per_method(preds)
    assert set(ck) == {"M1", "M3"}
    assert len(set(ck.values())) == 2, "two methods shared one checkpoint id"
    man = json.load(open(written[0]["manifest_skeleton_path"]))
    specs = man["generation_record"]["method_specs"]
    assert {m: specs[m]["checkpoint"] for m in ck} == ck, (
        "the manifest's checkpoint map disagrees with the rows it describes")


def test_two_methods_on_different_checkpoints_is_accepted_one_method_on_two_is_not(written):
    """The negative control: the rule is about a METHOD spanning checkpoints, not a file.

    A multi-method run carries one checkpoint per method by definition -- that is a normal
    comparison. Averaging two checkpoints into ONE method's number attributes the result to
    neither model, and that is what must be refused.
    """
    from sarsmith_eval.io.predictions import (MixedCheckpointError, assert_one_checkpoint_per_method,
                                                    load_predictions)
    preds = load_predictions(written[0]["predictions_path"])
    assert_one_checkpoint_per_method(preds)                 # two methods, two checkpoints: fine
    poisoned = list(preds)
    import copy as _copy
    bad = _copy.copy(poisoned[0])
    bad.checkpoint = "some-other-checkpoint@999"
    poisoned.append(bad)
    with pytest.raises(MixedCheckpointError):
        assert_one_checkpoint_per_method(poisoned)


def test_a_lost_attempt_reports_as_a_crashed_run_not_a_shorter_one(tmp_path):
    """Missing-attempt handling, explicitly: filled as error and RECORDED as filled."""
    from sarsmith_eval.baselines.writers import PredictionStream
    from sarsmith_model.inference import load_queries
    cfg = _cfg(tmp_path, methods=["M1"], out_dir=str(tmp_path / "lost"))
    be = SeedScriptedBackend({"M1": PRODUCT_POOL})
    qs = load_queries(QUERIES)
    run = run_method(be, qs, "M1", cfg, renderer=PromptRenderer(None),
                     decoding=STAND_IN_DECODING)
    run.attempts = [a for a in run.attempts if a.attempt_index != 7]     # a preemption
    s = PredictionStream(run.method_id, run.checkpoint, run.condition_id, run.root_seed,
                         budget=run.budget, is_stand_in=True)
    from sarsmith_model.writer_bridge import attempt_to_stream_row
    for a in run.attempts:
        s.add(attempt_to_stream_row(a))
    assert s.missing() and all(v == [7] for v in s.missing().values())
    n = s.fill_missing_as_error("simulated preemption")
    assert n == 4
    acct = s.accounting()
    assert acct["n_filled_as_error"] == 4 and not acct["missing"]
    assert acct["by_contract_status"]["error"] >= 4
    assert acct["emitted"] == 40, "the budget was silently reduced instead of recorded as lost"


# ---------------------------------------------------------------------------------------------
# Replay of the real stored baseline streams
# ---------------------------------------------------------------------------------------------

#: The three 48-query, K=50 development streams and the Hit@50 counts recorded for them.
#: MODE A (parent only). They are BASELINE INTEGRATION evidence and must never be read as, or
#: pooled with, a head-to-head against the goal-conditioned models -- the execution order says so
#: explicitly, and the two modes answer different questions. They are replayed here for one
#: purpose: to show the score entry point reproduces committed evidence exactly on real recorded
#: data rather than only on fixtures.
STORED_STREAMS = {
    "data/baselines/e2e_rules": {"frequent_edit": 8, "random_edit": 4},
    "data/baselines/e2e_mol2mol_v7": {"mol2mol": 10},
}


@pytest.mark.parametrize("rel", sorted(STORED_STREAMS))
def test_the_score_path_replays_the_stored_streams_to_the_recorded_counts(rel, tmp_path):
    """Replay, do not regenerate. A missing historical file is a skip, never a substitute."""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    d = os.path.join(root, rel)
    preds = os.path.join(d, "predictions.jsonl")
    man = os.path.join(d, "manifest.json")
    if not (os.path.exists(preds) and os.path.exists(man)):
        pytest.skip(f"stored stream {rel} is not in this checkout (data/ is gitignored); the "
                    "replay check did not run. Substitutes are explicitly forbidden.")
    out = tmp_path / os.path.basename(rel)
    res = score(preds, man, str(out))
    assert res["source"] == "real" and res["profile"] == "production"
    assert res["k_values"] == [1, 10, 50]
    assert res["all_accounted_for"] is True

    report = json.load(open(res["report_json"]))
    t0 = next(t for t in report["tables"] if t["table_id"] == "T0")
    counts = {}
    for row in t0["rows"]:
        counts[row["method"]] = counts.get(row["method"], 0) + (1 if row["hit_D"] == 1 else 0)
    assert counts == STORED_STREAMS[rel], (
        f"replay of {rel} gives {counts}, the recorded evidence says {STORED_STREAMS[rel]}. A "
        "discrepancy here is a change in the scoring path, the reference sets or the stream "
        "itself and must be investigated, not accepted.")

    # And the nesting property, on real data rather than on a fixture.
    t2 = next(t for t in report["tables"] if t["table_id"] == "T2")
    by_method = {}
    for row in t2["rows"]:
        by_method.setdefault(row["method"], {})[row["k"]] = row["hit_direct"]
    for method, at_k in by_method.items():
        vals = [float(at_k[k]) for k in sorted(at_k) if at_k[k] not in (None, "--")]
        assert vals == sorted(vals), f"{method} Hit@K is not monotone in K: {at_k}"


# ---------------------------------------------------------------------------------------------
# packaging/verify_package.py -- the gate a reviewer actually runs
# ---------------------------------------------------------------------------------------------

def _run_verifier(evidence_dir, tmp_path):
    """Invoke the reviewer's verifier as a reviewer would: a separate, isolated process."""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    script = os.path.join(root, "packaging", "verify_package.py")
    if not os.path.exists(script):
        pytest.skip("packaging/verify_package.py is not in this checkout")
    rep = str(tmp_path / "verify.json")
    subprocess.run([sys.executable, "-I", script, "--code", os.path.join(root, "src"),
                    "--evidence", str(evidence_dir), "--report", rep],
                   capture_output=True, cwd=root, check=False)
    with open(rep) as fh:
        return {c["name"]: c["status"] for c in json.load(fh)["checks"]}


@pytest.fixture(scope="module")
def _packaged_run(tmp_path_factory):
    """A real run of the pipeline, staged the way a review package stages it."""
    out = tmp_path_factory.mktemp("packaged")
    cfg = RunConfig(run_id="pkg-run", methods=["M1", "M2", "M3"], queries_path=QUERIES,
                    out_dir=str(out / "infer"),
                    backend={"kind": "seed_scripted", "by_task": POOL},
                    decoding="stand_in", budget=10, n_plans=5, n_products=2,
                    root_seed=20261222, condition_id="p0_none", pocket_mode="none",
                    parse_policy={"_default": "strict_tags"}, k_values=[1, 5, 10],
                    source="fixture",
                    held_out_programs=["FGFR4", "ZAP70", "historical_evaluation"])
    res = infer(cfg)
    ev = out / "ev"
    ev.mkdir()
    shutil.copy(res["package_stream_path"], ev)
    sc = score(res["predictions_path"], REFERENCE_MANIFEST, str(out / "score"),
               k_values=cfg.k_values)
    shutil.copy(sc["report_json"], ev / "report.json")
    return {"evidence": ev, "stream": ev / os.path.basename(res["package_stream_path"])}


def test_the_packaging_stream_passes_the_reviewers_verifier(_packaged_run, tmp_path):
    """The gate the reviewer runs, run here, on output this pipeline actually produced."""
    checks = _run_verifier(_packaged_run["evidence"], tmp_path)
    for name in ("ids", "slots", "methods", "leakage"):
        assert checks.get(name) == "OK", f"{name} is {checks.get(name)}, not OK: {checks}"


#: Each mutation and the ONE check it must break. A gate that passes is worth nothing until it
#: has been made to fail on purpose; these are the four ways the stream could be wrong.
_MUTATIONS = {
    "held_out_programme_in_a_prompt": ("leakage",
        lambda r: r.update(prompt=r["prompt"] + "\nNote: this is the ZAP70 programme.")),
    "reference_product_bytes_in_a_prompt": ("leakage",
        lambda r: r.update(reference_set=["CCOc1ccc(cc1)C(=O)Nc1ccc(F)cc1"],
                           prompt=r["prompt"] + "\nTARGET: CCOc1ccc(cc1)C(=O)Nc1ccc(F)cc1")),
    "one_method_on_two_checkpoints": ("methods",
        lambda r: r.update(checkpoint_id=r["checkpoint_id"] + "-OTHER")),
}


@pytest.mark.parametrize("mutation", sorted(_MUTATIONS))
def test_the_verifier_fails_each_mutation_and_only_the_right_check(_packaged_run, mutation,
                                                                   tmp_path):
    """Mutation test. Break one thing on purpose; exactly one check must notice."""
    expected, mutate = _MUTATIONS[mutation]
    ev = tmp_path / "ev"
    ev.mkdir()
    shutil.copy(_packaged_run["evidence"] / "report.json", ev)
    rows = [json.loads(l) for l in open(_packaged_run["stream"])]
    mutate(rows[7])
    with open(ev / os.path.basename(_packaged_run["stream"]), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    checks = _run_verifier(ev, tmp_path)
    assert checks.get(expected) == "FAIL", (
        f"mutation {mutation!r} did NOT break {expected}: {checks}. The check passes "
        "vacuously and proves nothing about a real stream.")


def test_a_silently_dropped_attempt_breaks_the_slot_reconciliation(_packaged_run, tmp_path):
    """The no-backfill discipline is only auditable if a missing slot is visible."""
    ev = tmp_path / "ev"
    ev.mkdir()
    shutil.copy(_packaged_run["evidence"] / "report.json", ev)
    rows = [json.loads(l) for l in open(_packaged_run["stream"])]
    del rows[7]
    with open(ev / os.path.basename(_packaged_run["stream"]), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    assert _run_verifier(ev, tmp_path).get("slots") == "FAIL"


def test_the_evaluator_contract_stream_is_not_the_packaging_stream(_packaged_run):
    """Two schemas, two files, on purpose -- and the scored one still carries no prompt.

    The packaging stream carries the prompt BECAUSE the leakage check needs something to scan.
    That is exactly what the prediction contract refuses on a scored row, which is why these
    cannot be one file. If the prompt ever reaches the scored stream, the contract's protection
    against a quote riding in on a prediction is gone.
    """
    pkg = [json.loads(l) for l in open(_packaged_run["stream"])]
    assert all("prompt" in r for r in pkg), "the packaging stream must carry the prompt"
    assert any(r["prompt"] for r in pkg), "an empty prompt field would scan vacuously"


# ---------------------------------------------------------------------------------------------
# Vacuity: a check that examined nothing must not report that it passed
# ---------------------------------------------------------------------------------------------
#
# Found by the coordinator in verify_package.py (`' '.join` over three absent fields is '  ',
# which is truthy, so a leakage scan reported 4800 prompts scanned and scanned nothing) and then
# found HERE by the same probe. These pin the shape, because it is easy to reintroduce: anywhere
# a count is taken over items iterated rather than items examined, an all-absent case reports
# coverage it never had.

def _attempt_with_prompt(prompt, idx=0):
    import dataclasses
    f = {fl.name: (fl.default if fl.default is not dataclasses.MISSING else None)
         for fl in dataclasses.fields(Attempt)}
    f.update(query_id="Q1", method_id="M1", checkpoint="ck", attempt_index=idx, seed=1,
             status="ok", prompt=prompt)
    return Attempt(**f)


def _run_with_prompts(*prompts):
    return GenerationRun(method_id="M1", checkpoint="ck", condition_id="c", root_seed=1,
                         budget=len(prompts),
                         attempts=[_attempt_with_prompt(p, i) for i, p in enumerate(prompts)],
                         plans=[])


@pytest.mark.parametrize("prompts", [(None,), ("",), ("   ",), (None, "", "  ")])
def test_the_held_out_check_refuses_rather_than_passing_over_absent_prompts(prompts):
    """Zero examinable prompts cannot be a clean result."""
    with pytest.raises(BridgeError) as exc:
        assert_no_held_out_programme_in_prompts([_run_with_prompts(*prompts)], ["ZAP70"])
    assert "nothing to examine" in str(exc.value)


def test_the_held_out_check_counts_what_it_examined_not_what_it_iterated():
    """Empty slots are legitimate (a malformed plan's downstream slots) -- but not counted."""
    rep = assert_no_held_out_programme_in_prompts(
        [_run_with_prompts("a clean prompt", None, "")], ["ZAP70"])
    assert rep["n_prompts_scanned"] == 1, "only one prompt was examinable"
    assert rep["n_prompts_empty_not_scanned"] == 2
    assert rep["hits"] == 0


def test_the_held_out_check_still_catches_a_real_leak():
    """The negative control: the fix must not have made the check unable to fail."""
    with pytest.raises(BridgeError) as exc:
        assert_no_held_out_programme_in_prompts(
            [_run_with_prompts("design against ZAP70 please")], ["ZAP70"])
    assert "held-out programme" in str(exc.value)


def test_an_all_empty_supplied_plan_set_reports_itself_as_vacuous():
    """rate_any_disclosure == 0.0 over nothing examinable is not 'no disclosure'."""
    from sarsmith_model.decode import aggregate_disclosure, disclosure_report
    parent, product = "CCOc1ccc(cc1)C(=O)Nc1ccccc1", "CCOc1ccc(cc1)C(=O)Nc1ccc(F)cc1"
    empty = aggregate_disclosure([disclosure_report(None, None, product, parent)
                                  for _ in range(4)])
    assert empty["n"] == 4 and empty["n_examinable"] == 0
    assert empty["vacuous"] is True and empty["rate_any_disclosure"] == 0.0
    assert "NOT A CLEAN RESULT" in empty["note_vacuous"]

    real = aggregate_disclosure([disclosure_report("fluorinate the ring", "add F",
                                                   product, parent) for _ in range(4)])
    assert real["n_examinable"] == 4 and "vacuous" not in real


def test_a_mean_over_unavailable_values_reports_its_real_denominator(written, tmp_path):
    """_mean drops None rather than scoring it zero -- so the contributing count is reported."""
    res, _ = written
    out = score(res["predictions_path"], REFERENCE_MANIFEST, str(tmp_path / "s"))
    mref = json.load(open(out["multi_reference_path"]))
    for agg in mref["aggregates"]:
        n = agg["n_contributing"]
        assert n["hit_D"] <= agg["n_queries"]
        if agg["group"] == NO_REFERENCE:
            assert n["hit_D"] == 0 and agg["query_weighted_hit_D"] is None, (
                "with no reference set, hit must be unavailable rather than zero")
        if agg["query_weighted_hit_D"] is not None:
            assert n["hit_D"] > 0, "a mean was reported over zero contributing values"


def test_the_enriched_package_stream_carries_sets_and_canonical_keys(written, tmp_path):
    """Score time attaches the reference SET and makes both sides of the match canonical.

    The reviewer's verifier compares `row['smiles'] in reference_set` as raw strings while the
    evaluator compares canonical molecule keys. Two spellings of one molecule are equal to the
    evaluator and unequal to a string comparison, so an un-canonicalised row would make the
    verifier recompute a lower Hit@k than the shipped report and raise a FALSE alarm -- which is
    how a reviewer learns to ignore a check. Both sides therefore carry the canonical key, and
    the raw output is preserved in `smiles_raw`.
    """
    res, _ = written
    out = score(res["predictions_path"], REFERENCE_MANIFEST, str(tmp_path / "s"))
    pkg = out.get("package_stream")
    assert pkg and pkg["n_rows_with_reference_set"] > 0, (
        "no row got a reference set; the reviewer's replay and product-bytes checks would "
        "skip rather than run")
    rows = [json.loads(l) for l in open(pkg["path"])]
    assert all("smiles_raw" in r for r in rows), "the raw output must be preserved"
    assert all(r.get("molkey_semantics") == "canonical_mol_key" for r in rows)
    # A set, never a single chosen gold.
    assert any(len(r.get("reference_set") or []) >= 2 for r in rows), (
        "the ambiguous queries must ship their whole set")
    # Canonical on both sides: anything claimed ok must be a key, not a raw spelling.
    from sarsmith_eval.molkey import accept_generated
    for r in rows:
        if r["status"] == "ok" and r["smiles"]:
            assert accept_generated(r["smiles_raw"]).key == r["smiles"]


def test_a_package_row_is_ok_only_when_the_attempt_actually_parsed(written, tmp_path):
    """An unparseable SMILES is a failure even though a string came back."""
    res, _ = written
    rows = [json.loads(l) for l in open(res["package_stream_path"])]
    for r in rows:
        if r["native_status"] in ("unparseable_smiles", "unparseable_output", "empty_generation"):
            assert r["status"] == "failed", (
                f"native {r['native_status']} must not be packaged as ok: a raw string is not "
                "a molecule, and the slot accounting would then count it as returned")
        if r["native_status"] == "plan_malformed":
            assert r["status"] == PACKAGE_STATUS_FAILED_PLAN


# ---------------------------------------------------------------------------------------------
# Untagged-but-valid output: the M0 control must not be misread
# ---------------------------------------------------------------------------------------------
#
# The training owner measured what frozen ChemDFM + zero-init LoRA emits at step 0: bare SMILES
# with no tags, e.g. `CCOc1ccc(C(=O)Nc2ccccc2)cc1C<|im_end|>`. Good chemistry, wrong format.
# Under the strict contract that is a failed attempt and stays one -- but pooled under
# `unparseable_output` it reads as "the frozen backbone cannot do the task", which is false.

#: The real measured output, verbatim, plus the cases it must stay distinct from.
_M0_STEP0_POOL = [
    "CCOc1ccc(C(=O)Nc2ccccc2)cc1C<|im_end|>",         # measured: valid molecule, no tags
    "COc1cccc(NC(=O)c2ccc(F)cc2)c1",                   # bare valid SMILES, no marker
    "rambling prose with no tags and no molecule",     # genuinely unparseable
    "<product>CCN</product>",                          # correctly tagged
]


@pytest.fixture(scope="module")
def _m0_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("m0shape")
    cfg = RunConfig(run_id="m0-shape", methods=["M0-Y"], queries_path=QUERIES,
                    out_dir=str(out / "infer"),
                    backend={"kind": "seed_scripted", "by_task": {"M1": _M0_STEP0_POOL}},
                    decoding="stand_in", budget=20, n_plans=1, n_products=20,
                    root_seed=20261222, condition_id="p0_none", pocket_mode="none",
                    parse_policy={"_default": "strict_tags"}, k_values=[1, 10, 20],
                    source="fixture")
    return infer(cfg), out


def test_untagged_valid_chemistry_is_counted_apart_from_malformed_text(_m0_run):
    """The two failure modes support opposite conclusions and must never be pooled."""
    res, _ = _m0_run
    acct = json.load(open(res["accounting_path"]))["M0-Y"]
    st = acct["by_native_status"]
    assert st.get("untagged_valid_smiles", 0) > 0, "the measured M0 output was not recognised"
    assert st.get("unparseable_output", 0) > 0, "genuinely malformed text must still be its own"
    assert "untagged_valid_smiles" in st and "unparseable_output" in st, (
        "pooling these two is the misreading this status exists to prevent")


def test_an_untagged_attempt_still_fails_and_recovers_nothing(_m0_run):
    """Counted, NOT accepted. The contract is not optional and no product is promoted."""
    res, _ = _m0_run
    acct = json.load(open(res["accounting_path"]))["M0-Y"]
    assert acct["untagged_but_valid"]["recovered_as_products"] == 0
    rows = [json.loads(l) for l in open(res["predictions_path"])]
    for r in rows:
        if r["status"] == "ok":
            continue
        assert not r.get("product_smiles_raw"), (
            "a failed attempt must not carry a product: promoting untagged output would give "
            "the frozen control credit the learned arms earn by following the format")
    # And the raw bytes are retained so the count can be audited.
    traces = [json.loads(l) for l in open(res["traces_path"])]
    untagged = [t for t in traces if t.get("status") == "untagged_valid_smiles"]
    assert untagged and all(t.get("raw_text") for t in untagged)
    assert all(t.get("untagged_canonical") for t in untagged), (
        "the canonical molecule must be retained, else the count cannot be checked")


def test_the_contract_collapses_both_to_invalid_which_is_why_the_count_exists(_m0_run):
    """The mapping is correct AND lossy; the loss is exactly what the separate line restores."""
    res, _ = _m0_run
    assert to_contract_status("untagged_valid_smiles") == "invalid"
    assert to_contract_status(ST_UNPARSEABLE_OUTPUT) == "invalid"
    assert "untagged_valid_smiles" in LOSSY_MAPPINGS_V93
    acct = json.load(open(res["accounting_path"]))["M0-Y"]
    st = acct["by_native_status"]
    rows = [json.loads(l) for l in open(res["predictions_path"])]
    n_invalid = sum(1 for r in rows if r["status"] == "invalid")
    assert n_invalid == st.get("untagged_valid_smiles", 0) + st.get("unparseable_output", 0), (
        "the contract pools them; the native line is the only place the split survives")


def test_the_shipped_report_states_the_format_compliance_caveat(_m0_run, tmp_path):
    """Item 3: a reader of the report must be told, without digging into accounting."""
    res, out = _m0_run
    sc = score(res["predictions_path"], REFERENCE_MANIFEST, str(tmp_path / "s"),
               k_values=[1, 10, 20])
    cav = sc.get("format_compliance_caveats") or {}
    assert "M0-Y" in cav, "the caveat is missing from the shipped report"
    text = cav["M0-Y"]["statement"]
    assert "FORMAT COMPLIANCE" in text and "frozen" in text.lower()
    assert cav["M0-Y"]["recovered_as_products"] == 0
    assert cav["M0-Y"]["n_untagged_but_valid"] > 0


def test_no_method_gets_a_looser_parse_policy_than_the_learned_arms():
    """M0 must not be handed leniency the trained arms do not get.

    `tags_anywhere` tolerates prose around the tags. It would not even have helped the untagged
    case -- a missing tag fails under both policies -- but an asymmetric rule favouring the
    control is the kind the execution order warns about, so the shipped defaults are uniform.
    """
    from sarsmith_model.inference import load_covf_config
    for name in ("example_run_config.json", "example_real_run_config.json"):
        pol = json.load(open(os.path.join(FIXTURES, name))).get("parse_policy") or {}
        assert set(pol) <= {"_default"}, (
            f"{name} gives a per-method parse policy: {pol}. Only a uniform default may ship.")
        assert pol.get("_default") == "strict_tags"


# ---------------------------------------------------------------------------------------------
# NaN: truthy, and not equal to itself
# ---------------------------------------------------------------------------------------------
#
# The fourth vacuity on this project was a truthy NaN that built a 1,181-paper clique in a split
# graph. Python's json accepts and emits bare NaN/Infinity, none of which are legal JSON. A NaN
# that gets in passes `if value:` and fails every equality check including against another NaN,
# so it travels as a plausible value rather than an error -- the same shape as the others.
# Measured before the fix: a query file with `"parent_smiles": NaN` loaded without complaint.

def test_a_nan_in_a_query_file_is_refused_not_carried(tmp_path):
    """It loaded fine before this, and would have rendered the string 'nan' as the molecule."""
    from sarsmith_model.inference import InferenceError, load_queries
    good = json.loads(open(QUERIES).readline())
    bad = dict(good, query_id="Q_NAN", parent_smiles=float("nan"))
    p = tmp_path / "nan_queries.jsonl"
    with open(p, "w") as fh:                       # json.dump writes a bare NaN by default
        fh.write(json.dumps(good) + "\n")
        fh.write(json.dumps(bad) + "\n")
    assert "NaN" in open(p).read(), "the fixture must actually contain the illegal token"
    with pytest.raises(InferenceError) as exc:
        load_queries(str(p))
    assert "not legal JSON" in str(exc.value)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_value_cannot_be_written(value):
    """Refusing to emit matters as much as refusing to read: the file would be illegal JSON."""
    from sarsmith_model.inference import json_dumps_strict
    with pytest.raises(ValueError):
        json_dumps_strict({"rate": value})
    assert json_dumps_strict({"rate": 0.5}) == '{"rate": 0.5}'


def test_a_nan_in_a_config_is_refused(tmp_path):
    """Configs go through the same door."""
    from sarsmith_model.inference import InferenceError, load_config
    p = tmp_path / "cfg.json"
    p.write_text('{"run_id": "x", "budget": NaN}')
    with pytest.raises(InferenceError):
        load_config(str(p))


def test_every_shipped_artifact_is_legal_json(written):
    """A reviewer's reader is not necessarily Python's, which is the lenient one."""
    res, _ = written
    for key in ("accounting_path", "manifest_skeleton_path"):
        text = open(res[key]).read()
        for token in ("NaN", "Infinity", "-Infinity"):
            assert token not in text, f"{key} contains the illegal token {token}"
        json.loads(text, parse_constant=lambda t: pytest.fail(f"non-finite {t} in {key}"))
    for key in ("predictions_path", "traces_path", "plans_path", "package_stream_path"):
        for line in open(res[key]):
            if line.strip():
                json.loads(line, parse_constant=lambda t: pytest.fail(f"non-finite {t}"))


# ---------------------------------------------------------------------------------------------
# Named the field, wrong spelling: the second way chemistry hides inside a format failure
# ---------------------------------------------------------------------------------------------
#
# The baselines owner measured this on their own marker: of 100 apparent format failures, 94
# carried the product field and differed only in CASE, so a headline 26.5% non-compliance was
# really 1.6%. Our own strictness, reported as the method's failure. I had the same blind spot --
# `<PRODUCT>` and `Product:` both landed in `unparseable_output`, pooled back into the bucket the
# untagged status had just been built to separate.
#
# The fix is NOT to accept them. It is to count them, uniformly, for every method.

#: A bare molecule, our tag in the wrong case, the field as a prose marker, and genuine junk.
#: These are PLAUSIBLE untrained-model outputs chosen to exercise the accounting -- this fixture
#: measures the bookkeeping, NOT ChemDFM. The real proportions are unknown until M0 runs.
_NOTATION_POOL = [
    "CCOc1ccc(C(=O)Nc2ccccc2)cc1C<|im_end|>",
    "<PRODUCT>CCOc1ccc(C(=O)Nc2ccccc2)cc1C</PRODUCT>",
    'Product: "CCOc1ccc(C(=O)Nc2ccccc2)cc1C"',
    "rambling prose with no field and no molecule",
]


@pytest.fixture(scope="module")
def _notation_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("notation")
    cfg = RunConfig(run_id="m0-notation", methods=["M0-Y"], queries_path=QUERIES,
                    out_dir=str(out / "infer"),
                    backend={"kind": "seed_scripted", "by_task": {"M1": _NOTATION_POOL}},
                    decoding="stand_in", budget=20, n_plans=1, n_products=20,
                    root_seed=20261222, condition_id="p0_none", pocket_mode="none",
                    parse_policy={"_default": "strict_tags"}, k_values=[1, 10, 20],
                    source="fixture")
    return infer(cfg), out


def test_a_wrong_spelling_of_the_field_is_counted_not_pooled_with_junk(_notation_run):
    """The number that would otherwise read as 'produced nothing usable'."""
    res, _ = _notation_run
    acct = json.load(open(res["accounting_path"]))["M0-Y"]
    ub = acct["untagged_but_valid"]
    nm = ub["near_miss_notation"]
    assert nm["n"] > 0, "no near miss was detected; the diagnostic is not wired in"
    assert set(nm["by_notation"]) == {"field_marker", "tag_case_variant"}, nm["by_notation"]
    # Every near miss sits INSIDE unparseable_output -- the status is unchanged by design.
    assert nm["n"] < acct["by_native_status"]["unparseable_output"], (
        "near misses must be a subset of unparseable_output, not a separate status")
    # And the two diagnostics together are the format total.
    assert ub["n_format_not_chemistry"] == ub["n"] + nm["n"]


def test_a_near_miss_recovers_nothing(_notation_run):
    """Counted, never accepted. Accepting would hand credit for the trained-on format away."""
    res, _ = _notation_run
    acct = json.load(open(res["accounting_path"]))["M0-Y"]
    assert acct["untagged_but_valid"]["recovered_as_products"] == 0
    for r in (json.loads(l) for l in open(res["predictions_path"])):
        if r["status"] != "ok":
            assert not r.get("product_smiles_raw")
    # The molecule is retained for auditing, in the trace only.
    traces = [json.loads(l) for l in open(res["traces_path"])]
    near = [t for t in traces if t.get("near_miss_notation")]
    assert near and all(t.get("near_miss_canonical") for t in near)


def test_the_caveat_separates_the_two_kinds_of_format_failure(_notation_run, tmp_path):
    """A reader must be able to tell 'no tag' from 'wrong spelling' without opening accounting."""
    res, _ = _notation_run
    sc = score(res["predictions_path"], REFERENCE_MANIFEST, str(tmp_path / "s"),
               k_values=[1, 10, 20])
    cav = (sc.get("format_compliance_caveats") or {})["M0-Y"]
    assert cav["n_format_not_chemistry"] == (cav["n_untagged_but_valid"]
                                             + cav["n_named_the_field_wrong_spelling"])
    assert cav["n_named_the_field_wrong_spelling"] > 0
    assert cav["recovered_as_products"] == 0
    assert "non-contract spelling" in cav["statement"]


def test_the_correctly_spelled_format_is_never_a_near_miss():
    """The negative control: the diagnostic must not fire on compliant output.

    If it did, every method would carry a near-miss count and the number would stop meaning
    anything -- the same way a check that passes on everything stops being a check.
    """
    from sarsmith_model.decode import recoverable_despite_format
    S = "CCOc1ccc(cc1)C(=O)Nc1ccc(F)cc1"
    assert recoverable_despite_format(f"<product>{S}</product>", ("product",)) is None
    assert recoverable_despite_format(S, ("product",)) is None, (
        "a bare molecule belongs to untagged_valid_smiles, not here; counting it twice would "
        "double the format total")
    assert recoverable_despite_format("Product: not-a-molecule(((", ("product",)) is None, (
        "naming the field is not enough -- the value must be a real molecule")


def test_a_truncation_abort_reaches_the_shipped_report(tmp_path):
    """A run that should be RERUN must say so in the report, not only in accounting.

    The accounting file is ours; the report is what a reader opens. An abort recorded only in the
    former is an abort nobody sees.
    """
    cfg = RunConfig(run_id="trunc-run", methods=["M1"], queries_path=QUERIES,
                    out_dir=str(tmp_path / "infer"),
                    backend={"kind": "seed_scripted", "by_task": POOL},
                    decoding="stand_in", budget=10, n_plans=5, n_products=2,
                    root_seed=20261222, condition_id="p0_none", pocket_mode="none",
                    parse_policy={"_default": "strict_tags"}, k_values=[1, 5, 10],
                    source="fixture",
                    held_out_programs=["FGFR4", "ZAP70", "historical_evaluation"])
    res = infer(cfg)

    # Mark one attempt as cut by our budget, in the manifest the report is built from. The
    # generation side of this is tested against a real backend in test_inference.py; what is
    # under test HERE is whether the bridge carries an abort through to the report.
    man = tmp_path / "infer" / "manifest_skeleton.json"
    m = json.loads(man.read_text())
    t = m["generation_record"]["accounting"]["M1"]["truncated_by_our_token_budget"]
    t["products"]["abort"] = True
    t["products"]["verdict"] = "ABORT: 1/8 truncated and unparseable. RAISE max_new_tokens."
    t["abort"] = True
    man.write_text(json.dumps(m, allow_nan=False, indent=2, sort_keys=True, default=str))

    sc = score(res["predictions_path"], REFERENCE_MANIFEST, str(tmp_path / "score"),
               k_values=cfg.k_values, generation_manifest_path=str(man))
    # ON DISK, not in the returned dict. report.json carries only `tables` and `title`, so a
    # caveat held in score()'s return value is a caveat no reviewer ever sees.
    cav = json.loads(open(sc["generation_caveats_path"]).read())
    assert "truncation_aborts" in cav, (
        "an abort recorded in accounting but absent from the shipped files is one nobody sees")
    assert "M1" in cav["truncation_aborts"]
    assert "Raise max_new_tokens and rerun" in cav["truncation_abort_statement"]
    assert cav["truncation_aborts"]["M1"]["task"] == "M1"
    assert "must not be read before a rerun" in cav["READ_ME_FIRST"]


def test_a_clean_run_carries_no_abort_statement(written):
    """Negative control: the statement must be absent, not merely false, on a clean run."""
    res, _ = written
    if not res.get("generation_caveats_path"):
        pytest.skip("this fixture does not score")
    cav = json.loads(open(res["generation_caveats_path"]).read())
    assert "truncation_aborts" not in cav and "truncation_abort_statement" not in cav


def test_the_report_says_what_a_decoding_fingerprint_certifies(written):
    """Three fingerprints across eight methods: a match means the same TASK's budget.

    Flagged by the coordinator: "fingerprint" implies more than it carries here, so the record
    has to say which property it is rather than let a reader assume the ordinary one.
    """
    res, _ = written
    man = json.loads(open(res["manifest_skeleton_path"]).read())
    blob = json.dumps(man)
    assert "decoding_fingerprint" in blob, "no per-method decoding record to check"
    n = blob.count('"decoding_fingerprint"')
    assert blob.count('"decoding_fingerprint_certifies"') == n, (
        f"{n} fingerprint(s) recorded but not all say what they certify")
    assert "same TASK's max_new_tokens" in blob and "NOT the same absolute" in blob


def test_every_caveat_exists_as_a_file_not_only_in_the_return_value(_m0_run, tmp_path):
    """Regression for a defect of MINE, found 2026-12-25.

    report.json as the evaluator writes it has exactly two keys, `tables` and `title`. Everything
    score() attaches -- the no-backfill evidence, the format-compliance caveat that stops M0's low
    score being read as incapacity, the source stamp, the truncation verdict -- was attached to
    the dict score() RETURNS. The tests read that dict, so they passed; a reviewer opening the
    directory would have found none of it.

    The M0 caveat is the one that mattered: without it a reader sees M0 near zero and concludes
    the frozen backbone cannot do the task, when what it cannot do is guess an output format it
    was never trained on.
    """
    res, out = _m0_run
    sc = score(res["predictions_path"], REFERENCE_MANIFEST, str(tmp_path / "score"),
               k_values=[1, 10, 20], generation_manifest_path=res["manifest_skeleton_path"])

    # The evaluator's own report is unchanged and still carries only its two keys, so nothing
    # downstream that compares it byte-for-byte is disturbed.
    rep = json.loads(open(sc["report_json"]).read())
    assert set(rep) == {"tables", "title"}, (
        f"report.json gained keys: {sorted(set(rep) - {'tables', 'title'})}. It is compared "
        "byte-for-byte between packages elsewhere and is not ours to reshape.")

    cav_path = sc["generation_caveats_path"]
    assert os.path.exists(cav_path), "the caveats must be a FILE, not a return value"
    cav = json.loads(open(cav_path).read())
    for key in ("format_compliance_caveats", "by_native_status", "native_status_note",
                "source_stamp_statement", "single_stream", "k_values"):
        assert key in cav, f"{key} reaches the return value but not the shipped directory"
    stmt = cav["format_compliance_caveats"]["M0-Y"]["statement"]
    assert "FORMAT COMPLIANCE" in stmt and "frozen" in stmt.lower()
    assert "report.json" in cav["READ_ME_FIRST"], (
        "the caveats file must point at the numbers it qualifies")


def test_nothing_to_compare_cannot_impersonate_the_chains_instability_finding():
    """Three states for a stability claim: proven stable, proven unstable, nothing compared.

    Prompted by the training owner finding that their overfit gate's own threshold metric returned
    0.0 for a run that generated nothing -- a FAIL for the wrong reason, sending a reader to debug
    the model rather than the empty run. The equivalent here is that prefix_stability is a CLAIMED
    PROOF in this deliverable, and `stable: False` is a finding I ship deliberately: the M3 chain
    is not prefix-stable across a change of n_plans. Two empty streams also returned False, so an
    absent comparison could impersonate that finding.
    """
    from sarsmith_model.writer_bridge import prefix_stability

    empty = prefix_stability([], [], 10)
    assert empty["stable"] is None and empty["comparable"] is False
    assert "NOT evidence of instability" in empty["verdict"]

    short = prefix_stability(
        [{"attempt_index": 0, "status": "ok", "product_smiles_raw": "CCO"}],
        [{"attempt_index": 0, "status": "ok", "product_smiles_raw": "CCO"}], 10)
    assert short["stable"] is None, "one attempt each cannot prove stability at k=10"
    assert short["comparable"] is False

    # Both REAL verdicts must survive, or this is just a gate nothing can pass.
    rows_a = [{"attempt_index": i, "status": "ok", "product_smiles_raw": "C" * (i + 1)}
              for i in range(10)]
    rows_b = [dict(r) for r in rows_a]
    same = prefix_stability(rows_a, rows_b, 10)
    assert same["stable"] is True and same["comparable"] is True

    rows_c = [dict(r, product_smiles_raw="N" * (r["attempt_index"] + 1)) for r in rows_a]
    diff = prefix_stability(rows_a, rows_c, 10)
    assert diff["stable"] is False and diff["comparable"] is True, (
        "a genuine divergence must still report False, not None -- that is the chain finding")
    assert diff["first_divergence_index"] == 0


# ---------------------------------------------------------------------------------------------
# Reference eligibility: the scored denominator
# ---------------------------------------------------------------------------------------------
#
# A reviewer found 3 of 16 development queries had exclusively disconnected references, so no
# generation could ever match them. They fed three guaranteed misses to every arm's denominator,
# identically, which is why no arm looked wrong.

_DEV_PANEL = "data/covf_v93_panels/DEV_QUERIES.json"


def test_eligibility_is_keyed_on_the_query_not_the_paper():
    """The failure shape this is built to prevent: a paper with two queries.

    On the 16-query panel paper_id and query_id are 1:1, so keying on either passes every test
    writable against that panel. A paper carrying one scoreable and one impossible query is where
    they diverge -- paper_id would exclude both, discarding a query that can be scored.
    """
    from sarsmith_model.writer_bridge import reference_eligibility
    qs = [
        {"query_id": "q_ok", "paper_id": "doc_same", "reference_products": ["CCO"]},
        {"query_id": "q_bad", "paper_id": "doc_same", "reference_products": ["CCO.Cl"]},
    ]
    r = reference_eligibility(qs)
    assert r["excluded_query_ids"] == ["q_bad"], (
        "only the impossible query is excluded; its paper-mate is still scoreable")
    assert r["n_eligible"] == 1
    assert r["per_query"]["q_ok"]["eligible"] is True
    assert r["per_query"]["q_bad"]["eligible"] is False
    assert r["keyed_on"] == "query_id"


def test_both_salt_counts_are_reported_even_when_one_is_zero():
    """A category whose complement is never printed is how a real extraction defect becomes a salt."""
    from sarsmith_model.writer_bridge import reference_eligibility
    r = reference_eligibility([
        {"query_id": "q1", "paper_id": "p", "reference_products": ["CCO.Cl", "CCN.[I-]"]},
    ])
    assert r["excluded_references_counterion_only"] == 2
    assert r["excluded_references_not_counterion_only"] == 0, "the empty side must still appear"
    assert "NOTHING WAS DESALTED" in r["salt_note"]
    assert "would also be incorrect" in r["salt_note"], (
        "'out of scope' and 'would be wrong' are different grounds; record the stronger one")


def test_an_unrecognised_fragment_is_not_called_an_extraction_defect():
    """The classifier cannot tell a bad extraction from a real multi-component species."""
    from sarsmith_model.writer_bridge import classify_disconnected
    salt = classify_disconnected("CCOc1ccccc1.Cl")
    assert salt["counterion_only"] is True

    # Two organic fragments: BOTH are substantive, and both are reported. This assertion was
    # rewritten when counterion identification stopped keying on size -- it previously named only
    # the smaller fragment, which presumed one of the two was a spectator.
    other = classify_disconnected("CCOc1ccccc1.c1ccccc1C(=O)NCCN")
    assert other["counterion_only"] is False
    assert other["n_substantive_fragments"] == 2
    assert set(other["unrecognised_fragments"]) == {"CCOc1ccccc1", "c1ccccc1C(=O)NCCN"}, (
        "neither fragment is a counterion, so neither may be silently cast as the species")
    assert "NOT a positive finding of an extraction defect" in other["note"], (
        "absence of a salt explanation is not evidence of a defect")


def test_a_list_copied_between_artifacts_stops_the_run():
    """Exclusions are a function applied per artifact, never a list copied between them."""
    from sarsmith_model.writer_bridge import BridgeError, assert_exclusions_match
    with pytest.raises(BridgeError, match="never a list copied between them"):
        assert_exclusions_match(["q_from_panel_A"], ["q_from_panel_B"], source="panel A (copied)")
    # The same artifact against itself agrees, or this is a guard nothing can pass.
    ok = assert_exclusions_match(["q1", "q2"], ["q2", "q1"], source="panel A")
    assert ok["agrees"] is True and ok["n_excluded"] == 2


@pytest.mark.skipif(not os.path.exists(_DEV_PANEL),
                    reason=f"{_DEV_PANEL} is not in this checkout (data/ is gitignored); the "
                           "measurement against the real panel did not run. Substitutes are "
                           "explicitly forbidden -- a synthetic panel proves nothing about it.")
def test_my_eligibility_agrees_with_the_published_panel_per_query():
    """One list as the source of membership, the chemistry as the check -- on the real artifact.

    This test first asserted 13 of 16, which was the panel's state when the reviewer found it.
    The data owner has since published replacements, so the panel is now 16 of 16 and the
    excluded papers live in its own report rather than in the query list. Asserting the historical
    numbers would have been asserting a state the artifact no longer has -- so what it checks now
    is the durable property: MY independent computation and THEIR published count agree for every
    query, which is the consistency check the exclusion design rests on.
    """
    from sarsmith_eval.molkey import accept_generated
    d = json.load(open(_DEV_PANEL))
    qs = d["queries"]
    assert len(qs) == 16, f"the development panel is 16 queries, found {len(qs)}"

    disagreements = []
    for q in qs:
        refs = [x for x in (q.get("reference_products") or []) if x]
        mine = sum(1 for x in refs if accept_generated(x).ok)
        if mine != q.get("n_recoverable_references"):
            disagreements.append((q["query_id"], mine, q.get("n_recoverable_references")))
    assert not disagreements, (
        f"published n_recoverable_references disagrees with accept_generated: {disagreements}. "
        "One of them is stale and neither answer may be scored.")

    # Every shipped query must be scoreable at all, which is the point of the replacements.
    assert all(q["n_recoverable_references"] > 0 for q in qs), (
        "a query with no recoverable reference cannot be hit by any generation and would feed a "
        "guaranteed miss to every arm's denominator identically")

    # BOTH SIDES OF THE SALT SPLIT MUST BE PRESENT. Presence, not nonzero-ness: the instruction
    # was to print the complement even when it is empty, and the pool's composition legitimately
    # changes between publications. I originally asserted > 0 here, which was my own addition and
    # was wrong -- it failed the moment the pool genuinely had no substantive-fragment exclusions.
    # A test that demands a category be non-empty is a test that forbids the clean case.
    rep = d["report"]
    for key in ("excluded_references_salt_or_counterion",
                "excluded_references_multiple_substantive_fragments"):
        assert key in rep, f"{key} must be printed even when zero"
        assert isinstance(rep[key], int)
    assert "NOT performed" in rep["desalting"]
    assert "never pooled" in rep["salt_vs_defect_note"]

    # THE ZERO IS A MEASUREMENT, PROVEN BY A POSITIVE CONTROL -- the data owner's, adopted on
    # their suggestion. My earlier `count > 0` was a proxy for "the detector works", and it was a
    # proxy their fix invalidated: the eight multi-fragment exclusions were all formate solvates
    # misfiled because RDKit's SaltRemover has no formate definition. Asserting the control fires
    # is the property I actually wanted.
    pc = rep["multi_fragment_detector_positive_control"]
    assert pc["detector_verified"] is True, pc.get("probes")
    # LIMITATION, stated where it is relied on: this control fires on PROBES, not on data. The
    # training owner's 28 real multi-fragment defects were retracted -- their cutoff was
    # "second-largest fragment <= 6 heavy atoms", so a 7-atom counterion beside a 43-atom drug
    # read as a defect; corrected to 114 salt / 1 defect. So nothing currently demonstrates the
    # detector firing on a real defect at scale, and a zero complement must not be read as
    # "no defects exist in the corpus".


def test_the_largest_fragment_is_measured_in_atoms_not_characters():
    """Regression for a bug my own test caught minutes after I wrote the classifier.

    `max(frags, key=len)` picks `[I-]` -- four characters, ONE atom -- over `CCN`, three
    characters and three atoms. The counterion becomes the "largest fragment" and the real
    molecule is reported as the salt. It gave the right answer on the development panel only
    because those molecules are 44-60 characters against a 2-4 character counterion: correct on
    the data at hand and wrong in general.
    """
    from sarsmith_model.writer_bridge import _heavy_atoms, classify_disconnected
    assert _heavy_atoms("[I-]") == 1 and _heavy_atoms("CCN") == 3, (
        "string length would rank these the other way round")
    small = classify_disconnected("CCN.[I-]")
    assert small["largest_fragment"] == "CCN", "the species, not the counterion"
    assert small["counterion_only"] is True
    # The real panel's shape must still classify the same way it did before the fix.
    big = classify_disconnected("CCCCCCCCCCCCCCC1(O)C(C)=C(C)C2=[N+](C)CCCN21.[I-]")
    assert big["counterion_only"] is True and big["other_fragments"] == ["[I-]"]


# ---------------------------------------------------------------------------------------------
# The shared scoring cascade -- ported fix, tested here because the test file is mine
# ---------------------------------------------------------------------------------------------
#
# The coordinator widened my "does anything take a largest fragment as the molecule" question to
# the repo and found all three of my bugs live in sarsmith_eval/scoring/cascade.py, on the
# matched comparison's critical path. They asked me to port the fix rather than write a second
# implementation. No shipped report contains a T5 table, so nothing retrospective is affected.

def test_the_cascade_c1_treats_a_parent_fragment_as_the_parent():
    """C1 compared the WHOLE parent only, so echoing a salt parent's body scored as novel."""
    from sarsmith_eval.scoring.cascade import Verdict, c1_valid_ligand
    parent = "Cl.Cl.O=C(Nc1ccc(NC2=NCCN2)cc1)c1ccc(NC2=NCCN2)cc1"
    body = "O=C(Nc1ccc(NC2=NCCN2)cc1)c1ccc(NC2=NCCN2)cc1"

    whole = c1_valid_ligand(parent, parent)
    assert whole.verdict is Verdict.FAIL and whole.reason == "output is the parent"
    echo = c1_valid_ligand(body, parent)
    assert echo.verdict is Verdict.FAIL, "echoing the body must not pass C1 as a novel ligand"
    assert echo.reason == "output is a fragment of the parent", (
        "and it is reported as the FRAGMENT case, so the two are distinguishable")

    # A genuine analogue of the same salt parent still passes.
    analogue = c1_valid_ligand(body.replace("c1ccc(NC2=NCCN2)cc1", "c1ccc(F)cc1"), parent)
    assert analogue.verdict is Verdict.PASS

    # Either half of a racemate-as-two-enantiomers parent is the input coming back.
    rac = "N[C@@H]1C[C@H]1c1ccccc1.N[C@H]1C[C@@H]1c1ccccc1"
    for half in ("N[C@@H]1C[C@H]1c1ccccc1", "N[C@H]1C[C@@H]1c1ccccc1"):
        assert c1_valid_ligand(half, rac).verdict is Verdict.FAIL


def test_the_cascade_picks_the_molecule_by_identity_not_size():
    """A tartrate salt had tartaric acid chosen over the drug, failing C2 for a lost warhead."""
    from rdkit import Chem
    from sarsmith_eval.scoring.cascade import _largest_fragment, _principal_fragment

    tartrate = Chem.MolFromSmiles("CCOc1ccccc1.O=C(O)C(O)C(O)C(=O)O")
    frag, basis = _principal_fragment(tartrate)
    assert Chem.MolToSmiles(frag) == "CCOc1ccccc1"
    assert basis == "sole_substantive_fragment"
    assert Chem.MolToSmiles(_largest_fragment(tartrate)) != Chem.MolToSmiles(frag), (
        "size and identity must still disagree here, or this has stopped testing anything")

    # Two substantive fragments: the choice IS arbitrary and must say so rather than be confident.
    rac = Chem.MolFromSmiles("N[C@@H]1C[C@H]1c1ccccc1.N[C@H]1C[C@@H]1c1ccccc1")
    _, rbasis = _principal_fragment(rac)
    assert rbasis == "largest_of_several_substantive"
    assert rbasis.startswith("largest_"), "the arbitrary case is detectable by the caller"

    # C1's largest_fragment_fraction stays SIZE-based: it asks a genuine question about size.
    from sarsmith_eval.scoring.cascade import c1_valid_ligand
    r = c1_valid_ligand("CCOc1ccccc1.O=C(O)C(O)C(O)C(=O)O", None)
    assert "largest_fragment_fraction" in r.measurements


def test_the_counterion_list_has_exactly_one_copy():
    """Two lists classifying the same molecule differently is the defect, not the fix."""
    from sarsmith_eval.scoring.cascade import FORMULATION_FRAGMENTS
    from sarsmith_model.writer_bridge import _COUNTERIONS
    assert _COUNTERIONS is FORMULATION_FRAGMENTS, (
        "the model package must import the evaluator's list, not keep its own; the evaluator is "
        "the lower layer so the dependency runs that way")


def _corpus_multifragment_records():
    """Multi-fragment records from the panels, or from the shipped fixture when they are absent.

    The live corpus wins whenever it is present, so both tests that read this keep growing with
    the panels. The fixture stands in only in a clean checkout, where the panels are gitignored
    and these tests FAILED rather than skipped -- correctly, since a bare checkout carries no
    PROVENANCE.json to declare the exclusion. It is derived, not hand-written:
    tests/fixtures/make_counterion_fixture.py, train split only.

    Returns (records, source) so an assertion message can say which it read.
    """
    import glob
    import json
    import os

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
    panels = sorted(glob.glob(os.path.join(root, "data", "covf_v93_panels",
                                           "matched_core_*_v1.jsonl")))
    if panels:
        out = []
        for f in panels:
            for line in open(f):
                r = json.loads(line)
                for field in ("parent_smiles", "product", "product_smiles"):
                    smi = r.get(field) or ""
                    if smi.count(".") >= 1:
                        out.append({"paper_id": r.get("paper_id"), "field": field,
                                    "smiles": smi})
        return out, "live corpus (%d panel files)" % len(panels)
    fx = os.path.join(root, "tests", "fixtures", "corpus_multifragment_records.json")
    return json.load(open(fx))["records"], "shipped fixture (clean checkout, train split only)"


def _corpus_minor_fragments():
    """Minor fragments ACTUALLY present in the corpus, derived at test time.

    Keyed on the corpus and not on another owner's symbol: this test used to read
    ``panels.EXTRA_COUNTERIONS``, which vanished the moment they adopted the single vocabulary --
    so the test broke for the very change it had asked for. The corpus is the durable reference,
    and it stays honest as the panels grow. Derived from _corpus_multifragment_records so the
    species list and the record list cannot drift apart.
    """
    from rdkit import Chem
    from sarsmith_eval.scoring.cascade import _is_formulation_fragment
    records, _src = _corpus_multifragment_records()
    seen = {}
    for r in records:
        frags = [x for x in r["smiles"].split(".") if x]
        if len(frags) < 2:
            continue
        for x in frags:
            m = Chem.MolFromSmiles(x, sanitize=False)
            if m is not None and _is_formulation_fragment(m):
                seen[x] = seen.get(x, 0) + 1
    return seen


def test_every_corpus_counterion_resolves_by_identity_not_by_fallback():
    """ASSERTING THAT SIZE AND IDENTITY DISAGREE WAS NECESSARY AND NOT SUFFICIENT.

    My earlier test pinned that _largest_fragment and _principal_fragment disagree on a tartrate
    salt. They did -- but the identity path never reached a verdict there: the vocabulary held
    tartaric acid only in its FLAT form while the corpus writes stereocentres, so the entry never
    matched, the lookup recognised neither fragment, concluded "several substantive" and FELL
    THROUGH to size, picking tartaric acid. The assertion was satisfied while the behaviour was
    exactly what it was written to prevent.

    An unmatched vocabulary entry fails OPEN into the size fallback, so a short vocabulary is
    SILENT. What has to be pinned is the BASIS: a species the corpus actually contains must
    resolve as sole_substantive_fragment. `largest_of_several_substantive` on a plain salt means
    the vocabulary is short, and nothing failed when it was.
    """
    _why = _AC.skip_reason('data/covf_v93_panels')
    if _why:
        pytest.skip(_why)
    from rdkit import Chem
    from sarsmith_eval.scoring.cascade import _principal_fragment

    species = _corpus_minor_fragments()
    assert len(species) >= 5, f"too few corpus species to be a real check: {species}"
    # The stereo form is the one the corpus writes and the regression that started this.
    assert any("@" in s for s in species), (
        "no stereo-written counterion in the corpus sample -- the regression case is absent and "
        "this test has stopped covering it")

    drug = "CCOc1ccc(C(=O)NCCN)cc1"
    drug_key = Chem.MolToSmiles(Chem.MolFromSmiles(drug))
    fell_through = []
    for smi in sorted(species):
        mol = Chem.MolFromSmiles(f"{smi}.{drug}")
        if mol is None:
            continue
        frag, basis = _principal_fragment(mol)
        if basis != "sole_substantive_fragment" or Chem.MolToSmiles(frag) != drug_key:
            fell_through.append((smi, species[smi], basis, Chem.MolToSmiles(frag)))
    assert not fell_through, (
        "these species occur in the corpus but are not resolved by identity, so the rule "
        f"silently deferred to size: {fell_through}")


def test_there_is_exactly_one_counterion_vocabulary():
    """Two lists make 'checkable against an external reference' ambiguous about WHICH list."""
    import inspect

    from sarsmith_model.data import panels
    from sarsmith_eval.scoring import cascade

    src = inspect.getsource(panels)
    assert "_is_formulation_fragment" in src, (
        "panels must consult the evaluator's vocabulary rather than carry its own")
    assert not hasattr(panels, "EXTRA_COUNTERIONS"), (
        "EXTRA_COUNTERIONS is a second vocabulary; its six corpus species were missing from the "
        "evaluator and the cascade picked the counterion on tartrate and tosylate until merged")
    # writer_bridge holds the same object, not a copy of its contents.
    from sarsmith_model.writer_bridge import _COUNTERIONS
    assert _COUNTERIONS is cascade.FORMULATION_FRAGMENTS


def test_a_species_matches_in_every_form_the_corpus_writes_it_in():
    """CHARGE WAS THE SAME TRAP AS STEREO, ONE AXIS OVER, AND IT WAS LIVE.

    After the stereo fix, `Cc1ccc(S(=O)(=O)[O-])cc1` still was not
    `Cc1ccc(S(=O)(=O)O)cc1`, so a tosylate written as the ANION missed the vocabulary and the
    lookup failed open into size -- picking the counterion. The data owner had already measured
    the exposure without anyone connecting it: 305 of 336 minor fragments are written neutral, so
    31 are written CHARGED and were matched only by whichever form someone happened to type.

    Stereo was one way a species becomes two canonical strings; charge is another; there will be
    a third. So the vocabulary is now keyed on a NORMALISED species (neutralised, stereo
    stripped) and the burden sits on one function rather than on the completeness of a list.
    """
    from rdkit import Chem
    from sarsmith_eval.scoring.cascade import _principal_fragment

    drug = "CCOc1ccc(C(=O)NCCN)cc1"
    drug_key = Chem.MolToSmiles(Chem.MolFromSmiles(drug))
    # Each pair is ONE species written two ways. Both must resolve identically.
    pairs = {
        "tosylate": ("Cc1ccc(S(=O)(=O)O)cc1", "Cc1ccc(S(=O)(=O)[O-])cc1"),
        "mesylate": ("CS(=O)(=O)O", "CS(=O)(=O)[O-]"),
        "fumarate": ("O=C(O)/C=C/C(=O)O", "[O-]C(=O)/C=C/C(=O)[O-]"),
        "L-tartrate": ("O=C(O)[C@H](O)[C@@H](O)C(=O)O",
                       "[O-]C(=O)[C@H](O)[C@@H](O)C(=O)[O-]"),
        "D-tartrate": ("O=C(O)[C@@H](O)[C@H](O)C(=O)O",
                       "[O-]C(=O)[C@@H](O)[C@H](O)C(=O)[O-]"),
    }
    bad = []
    for name, forms in pairs.items():
        for form in forms:
            frag, basis = _principal_fragment(Chem.MolFromSmiles(f"{form}.{drug}"))
            if basis != "sole_substantive_fragment" or Chem.MolToSmiles(frag) != drug_key:
                bad.append((name, form, basis))
    assert not bad, f"these forms of a known species did not resolve by identity: {bad}"


def test_the_principal_fragment_is_never_itself_a_counterion():
    """The property, asserted over the whole corpus rather than over probes.

    Stronger than checking a hand list: whatever the vocabulary knows or misses, the fragment
    chosen as THE MOLECULE must never be one the vocabulary recognises as formulation. A miss
    that falls through to size is only harmful when it picks the counterion, and this is the
    assertion that catches that however the miss arises.
    """
    from rdkit import Chem
    from sarsmith_eval.scoring.cascade import (_is_formulation_fragment,
                                                     _principal_fragment)
    offenders, examined = [], 0
    records, source = _corpus_multifragment_records()
    for r in records:
        mol = Chem.MolFromSmiles(r["smiles"])
        if mol is None:
            continue
        examined += 1
        frag, basis = _principal_fragment(mol)
        if frag is not None and _is_formulation_fragment(frag):
            offenders.append((r.get("paper_id"), r["field"], Chem.MolToSmiles(frag), basis))
    assert examined >= 50, f"only {examined} multi-fragment records examined, from {source}"
    assert not offenders, f"a counterion was chosen as the molecule: {offenders[:5]}"


def test_normalisation_does_not_turn_a_drug_into_a_counterion():
    """The risk the normaliser creates, pinned as a negative control.

    Neutralising before lookup could in principle collapse a real molecule onto a counterion key.
    RDKit's Uncharger is conservative -- it neutralises a carboxylate or sulfonate but leaves
    [Na+] and a quaternary ammonium charged, because those cannot be neutralised without changing
    the species -- so a quaternary-ammonium DRUG beside its iodide must still resolve to the drug.
    """
    from rdkit import Chem
    from sarsmith_eval.scoring.cascade import _principal_fragment

    frag, basis = _principal_fragment(Chem.MolFromSmiles("[I-].C[N+](C)(C)Cc1ccccc1"))
    assert Chem.MolToSmiles(frag) == Chem.MolToSmiles(
        Chem.MolFromSmiles("C[N+](C)(C)Cc1ccccc1"))
    assert basis == "sole_substantive_fragment"

    # And the genuinely-multi-substantive controls must still refuse to pick confidently.
    for smi in ("N[C@@H]1C[C@H]1c1ccccc1.N[C@H]1C[C@@H]1c1ccccc1",
                "CCOc1ccccc1.c1ccccc1C(=O)NCCN"):
        assert _principal_fragment(Chem.MolFromSmiles(smi))[1] == (
            "largest_of_several_substantive"), f"{smi} stopped being flagged as arbitrary"


def _ns(**kw):
    import types
    kw.setdefault("condition_id", "p0_none")
    kw.setdefault("identity_manifest", None)
    return types.SimpleNamespace(**kw)


def test_paper_id_joins_from_the_scoring_artifact_and_says_so():
    """The manifest wrote paper_id: null for all 46 rows of the primary comparison's panel.

    Not a decision anyone took -- the supplied E1Dev input carries no paper_id at any level, which
    is correct for a generation input. The value sits in the scoring artifact keyed by query_id
    and the join is total.
    """
    import os

    import pytest

    from sarsmith_model.inference import load_queries
    from sarsmith_model.writer_bridge import _queries_block
    inp = "data/e1dev_panel/supplied/E1Dev_inputs.json"
    ident = "data/e1dev_panel/supplied/E1Dev_scoring_only.json"
    if not (os.path.isfile(inp) and os.path.isfile(ident)):
        pytest.skip("the supplied E1Dev panel is not in this checkout")

    qs = load_queries(inp)
    assert all(q.paper_id is None for q in qs), "the input must still carry no paper_id"
    blk = _queries_block(qs, _ns(identity_manifest=ident))
    assert len(blk) == 46
    assert all(v["paper_id"] for v in blk.values()), "the join is total; nulls mean it broke"
    assert all(v["paper_id_source"].startswith("joined_on_query_id:") for v in blk.values())
    assert len({v["paper_id"] for v in blk.values()}) == 46, "46 distinct papers"

    # ONLY paper_id CROSSES. The scoring artifact also carries `direct` -- the gold products --
    # and `engine`; a join written as a merge would bring them along.
    for v in blk.values():
        assert "direct" not in v and "engine" not in v and "pair_uids" not in v, v


def test_an_unjoinable_paper_id_is_a_named_absence_not_a_null():
    """An absence with no note is indistinguishable from an omission -- and so is a value."""
    import json

    from sarsmith_model.inference import Query
    from sarsmith_model.writer_bridge import _queries_block
    q = Query(query_id="q1", parent_smiles="CCO", objective="x")

    # nothing configured
    blk = _queries_block([q], _ns())
    assert blk["q1"]["paper_id"] is None
    assert "no identity_manifest configured" in blk["q1"]["paper_id_source"]

    # configured but the query is not in it
    import tempfile
    p = f"{tempfile.mkdtemp()}/ident.json"
    json.dump({"other": {"paper_id": "doc_9"}}, open(p, "w"))
    blk2 = _queries_block([q], _ns(identity_manifest=p))
    assert blk2["q1"]["paper_id"] is None
    assert "query_id not in" in blk2["q1"]["paper_id_source"], blk2["q1"]["paper_id_source"]

    # configured but missing from disk -- a stated reason, never a silent null
    blk3 = _queries_block([q], _ns(identity_manifest="/nonexistent/ident.json"))
    assert "does not exist" in blk3["q1"]["paper_id_source"]


def test_the_input_panel_wins_over_the_join():
    """A joined value must never overwrite one the input actually carried, or the manifest stops
    reporting what the generation side was given."""
    import json
    import tempfile

    from sarsmith_model.inference import Query
    from sarsmith_model.writer_bridge import _queries_block
    p = f"{tempfile.mkdtemp()}/ident.json"
    json.dump({"q1": {"paper_id": "doc_FROM_SCORING"}}, open(p, "w"))
    q = Query(query_id="q1", parent_smiles="CCO", objective="x", paper_id="doc_FROM_INPUT")
    blk = _queries_block([q], _ns(identity_manifest=p))
    assert blk["q1"]["paper_id"] == "doc_FROM_INPUT"
    assert blk["q1"]["paper_id_source"] == "input_panel"


def test_a_failed_canonicalisation_does_not_preempt_the_normalised_lookup():
    """The trap I warned the baselines owner about, in the function I warned them from.

    The except around the flat canonicalisation used to `return False`, skipping the normalised
    lookup entirely -- the path that exists precisely to catch what the flat one misses -- and
    returning a confident "not formulation". I could not demonstrate it firing on any probe and
    fixed the structure anyway: "I could not reach it" is not "it cannot happen", and a lookup
    that falls back on a miss cannot report that it missed.
    """
    from rdkit import Chem
    from sarsmith_eval.scoring import cascade

    calls = []
    real = cascade.Chem.MolToSmiles

    def exploding(mol, *a, **kw):
        calls.append(1)
        if len(calls) <= 2:                      # both flat attempts blow up
            raise RuntimeError("planted canonicalisation failure")
        return real(mol, *a, **kw)

    frag = Chem.MolFromSmiles("Cc1ccc(S(=O)(=O)[O-])cc1")   # a tosylate anion: in the vocabulary
    cascade.Chem.MolToSmiles = exploding
    try:
        verdict = cascade._is_formulation_fragment(frag)
    finally:
        cascade.Chem.MolToSmiles = real
    assert verdict is True, (
        "with both flat attempts raising, the normalised lookup must still run and recognise the "
        "species; returning False there is a confident wrong answer")
    assert len(calls) >= 3, f"the normalised path was never attempted: {len(calls)} calls"


def test_a_lone_counterion_parent_is_never_classified_away():
    """The baselines owner's measured asymmetry: acetate IS in the vocabulary, correctly.

    So a caller applying the lookup without first asking whether the fragment is the WHOLE record
    would delete a legitimate lone-acetate parent and leave nothing. The single-fragment early
    return in _principal_fragment is the only thing between that and a silently empty record, so
    it is pinned here rather than trusted.
    """
    from rdkit import Chem
    from sarsmith_eval.scoring.cascade import (_is_formulation_fragment,
                                                     _principal_fragment)
    acetate = Chem.MolFromSmiles("CC(=O)O")
    assert _is_formulation_fragment(acetate) is True, "acetate is a counterion, correctly"

    frag, basis = _principal_fragment(acetate)
    assert basis == "sole_fragment", basis
    assert Chem.MolToSmiles(frag) == "CC(=O)O", (
        "a record that IS acetate must come back as itself; the vocabulary applies to choosing "
        "among fragments, never to deleting the only one")


def test_a_reconciliation_can_be_done_from_the_manifest_alone(written):
    """THE CRITERION, adopted from the baselines owner: the resolved artifact must record
    everything the audit will later need to check, and the test of that is whether a
    reconciliation can be done FROM IT ALONE.

    They hit the class three times in one day -- `k` absent, so reconciling 46 x 50 = 2,300 meant
    reading the output file; the budget absent; the parse policy absent entirely, so "identical
    primary parsing policy within a matched comparison" could not be checked config-to-config as
    the spec requires. Each looked like a missing field and the class is that the artifact was
    written to describe the run rather than to answer the questions asked of it afterwards.

    Asserted as the PROPERTY, not as a field list, so it keeps meaning something as fields change:
    take only the manifest, and derive the schedule and the parsing policy without opening
    anything else.
    """
    res, _ = written
    man = json.load(open(res["manifest_skeleton_path"]))

    # 1. The schedule reconciles: queries x budget == what the run says it scheduled.
    queries = man.get("queries") or {}
    budget = man.get("budget")
    assert queries and isinstance(budget, int) and budget > 0, (queries and len(queries), budget)
    scheduled = len(queries) * budget
    assert scheduled > 0

    # 2. The prefix grid is present, so Recall@K is checkable without the output file.
    ks = man.get("k_values")
    assert ks and all(isinstance(k, int) for k in ks), ks
    assert max(ks) <= budget, (
        f"k_values {ks} exceed the per-query budget {budget}: a prefix longer than the schedule "
        "cannot be evaluated, and the manifest alone should expose that")

    # 3. The parsing policy is resolvable PER METHOD, which is what makes the matched-comparison
    #    requirement checkable config-to-config instead of by re-parsing the stream.
    # Read from method_specs, which is where the resolved policy is actually stamped. My first
    # version read generation_record.streams[].parse_policy, got None for every method, and I
    # was one edit from "fixing" an artifact that was already correct -- the probe being the
    # likelier defect when it disagrees, which is the rule this team adopted this afternoon.
    specs = (man.get("generation_record") or {}).get("method_specs") or {}
    assert specs, sorted((man.get("generation_record") or {}))
    policies = {m: v.get("parse_policy") for m, v in specs.items()}
    assert all(p for p in policies.values()), policies
    assert len(set(policies.values())) == 1, (
        "two methods in one manifest resolved to DIFFERENT parse policies: %s -- a frozen arm "
        "read with a more permissive parser than the trained arm it is compared against is the "
        "asymmetry that was recorded as removed while the fallback still carried it" % policies)
