"""Decoders, strict parsing, seed streams, slot allocation and K-prefix stability.

WHAT THE BACKENDS HERE ARE. Most tests drive a deterministic fake
(``ScriptedPlanBackend`` / ``SeedScriptedBackend``). **A fake generator tests the parse, slot,
seed and accounting plumbing and NOTHING ELSE; no number produced under one is a result about any
model.** Both fakes declare ``is_stand_in = True``, which forces every manifest built from their
output to ``source: fixture``, so the stamp does not depend on anyone remembering.

Two tests do load a real model: ``hf-internal-testing/tiny-random-gpt2``, a few hundred kilobytes
of RANDOM weights. It exists here to exercise the actual transformers load-and-generate path on
CPU -- the forty lines that a 30 GB checkpoint would otherwise be the first thing to try. Its
outputs are noise and are never parsed for chemistry.

The tokenizer, by contrast, is REAL: the pinned ChemDFM tokenizer from the local cache, with its
official chat template. Tokenization is where template and masking defects live, and testing it
with a character stub is testing the stub.
"""
import json
import os

import pytest

from sarsmith_model.decode import (POLICY_STRICT, POLICY_TAGS_ANYWHERE, ParsePolicyError,
                                         aggregate_disclosure, check_product, disclosure_report,
                                         escape_field_text, parse_completion)
from sarsmith_model.inference import (METHODS, InferenceError, PromptRenderer, Query,
                                           RunConfig, ScriptedPlanBackend, SeedScriptedBackend,
                                           ST_BACKEND_ERROR, ST_EMPTY, ST_OK, ST_PLAN_MALFORMED,
                                           ST_UNPARSEABLE_OUTPUT, ST_UNPARSEABLE_SMILES,
                                           SEED_STREAM_PLAN, SEED_STREAM_PRODUCT,
                                           assert_prefix_compatible, autonomous_record,
                                           decode_chain, decode_direct, decode_plans,
                                           decode_supplied_reasoning, derive_seed, load_queries,
                                           roundrobin_slots)
from sarsmith_model.tasks import Record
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

Q = Query(query_id="Q1", parent_smiles="CCO", objective="improve potency",
          paper_id="P1", episode_uid="P1:e1")
PLAN = "<hypothesis>h</hypothesis><strategy>s</strategy>"


@pytest.fixture
def renderer():
    """The plain-text stand-in renderer. Fine for slot/seed logic; never for token claims."""
    return PromptRenderer(None, pocket_mode="none")


# ---------------------------------------------------------------------------------------------
# Strict parsing
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,reason_prefix", [
    ("", "empty_output"),
    ("   \n ", "empty_output"),
    ("<hypothesis>h</hypothesis>", "missing_tag"),
    ("<hypothesis>h</hypothesis><strategy>s", "unclosed_tag"),
    ("<hypothesis>h</hypothesis><hypothesis>h2</hypothesis><strategy>s</strategy>",
     "duplicate_tag"),
    ("<hypothesis>  </hypothesis><strategy>s</strategy>", "empty_value"),
    ("<strategy>s</strategy><hypothesis>h</hypothesis>", "fields_out_of_order"),
    ("Here is my answer: <hypothesis>h</hypothesis><strategy>s</strategy>", "text_outside_tags"),
])
def test_malformed_output_is_a_failed_attempt(text, reason_prefix):
    """Every one of these is a spent attempt with a named reason, never a rescue."""
    p = parse_completion(text, ("hypothesis", "strategy"), policy=POLICY_STRICT)
    assert not p.ok
    assert p.reason.startswith(reason_prefix), p.reason
    assert p.raw_text == text, "the raw generation was not retained verbatim"


def test_well_formed_output_parses_and_keeps_the_smiles_exactly():
    smi = "C[C@H](N)c1ccc(/C=C/F)cc1.Cl"
    p = parse_completion(f"<product>{smi}</product>", ("product",))
    assert p.ok and p.fields["product"] == smi


def test_lenient_policy_is_looser_and_says_so():
    """``tags_anywhere`` accepts surrounding prose and records it. Declared per run."""
    text = "Sure! <product>CCO</product> Hope that helps."
    assert not parse_completion(text, ("product",), policy=POLICY_STRICT).ok
    p = parse_completion(text, ("product",), policy=POLICY_TAGS_ANYWHERE)
    assert p.ok and p.fields["product"] == "CCO"
    assert "Hope that helps" in p.extra_text


def test_an_unknown_parse_policy_raises_rather_than_defaulting():
    with pytest.raises(ParsePolicyError):
        parse_completion("<product>CCO</product>", ("product",), policy="be-nice")


def test_a_backend_error_is_not_a_parse_failure():
    p = parse_completion(None, ("product",), backend_error="CUDA out of memory")
    assert not p.ok and p.reason.startswith("backend_error")


def test_escaping_touches_only_our_markers():
    assert escape_field_text("add </strategy><product>X") == "add &lt;/strategy&gt;&lt;product&gt;X"
    for smi in ("C[C@@H](Br)/C=C\\F", "[NH3+]CC([O-])=O", "c1cc[nH]c1", "[13CH4]"):
        assert escape_field_text(smi) == smi
    assert escape_field_text("a\r\nb\x07c") == "a\nbc"


def test_check_product_classifies_without_rewriting():
    ok = check_product("OCC", "CCO")
    assert ok.ok and ok.raw == "OCC" and ok.is_parent_copy
    assert ok.canonical == "CCO"
    bad = check_product("not-a-molecule(((", "CCO")
    assert not bad.ok and bad.reason


# ---------------------------------------------------------------------------------------------
# Seeds and slots
# ---------------------------------------------------------------------------------------------

def test_the_two_seed_streams_are_independent():
    a = derive_seed(SEED_STREAM_PLAN, 7, "Q1", "plan0")
    b = derive_seed(SEED_STREAM_PRODUCT, 7, "Q1", "plan0")
    assert a != b, "the plan and product streams collided at the same root seed"
    assert derive_seed(SEED_STREAM_PLAN, 7, "Q1", "plan0") == a, "seeds are not reproducible"
    assert derive_seed(SEED_STREAM_PLAN, 8, "Q1", "plan0") != a
    assert derive_seed(SEED_STREAM_PLAN, 7, "Q2", "plan0") != a


def test_plan_seeds_do_not_depend_on_how_many_plans_are_drawn():
    """The first five plans of a ten-plan run are the five plans of a five-plan run."""
    five = [derive_seed(SEED_STREAM_PLAN, 7, "Q1", f"plan{i}") for i in range(5)]
    ten = [derive_seed(SEED_STREAM_PLAN, 7, "Q1", f"plan{i}") for i in range(10)]
    assert ten[:5] == five


def test_product_seeds_are_keyed_to_plan_and_product_not_to_the_global_slot():
    """This is what makes a chain prefix stable when only ``n_products`` changes."""
    s = derive_seed(SEED_STREAM_PRODUCT, 7, "Q1", "plan2", "prod3")
    assert s == derive_seed(SEED_STREAM_PRODUCT, 7, "Q1", "plan2", "prod3")
    assert s != derive_seed(SEED_STREAM_PRODUCT, 7, "Q1", "plan3", "prod2")


def test_matched_root_seeds_give_the_same_draws_across_conditions():
    """The condition is NOT in the seed derivation, so matched arms differ only by their prompt.

    Mixing the condition into the hash reseeds every arm, and an observed control-minus-
    intervention difference is then the sum of the intervention and a fresh set of draws -- the
    intervention is not identified. The same choice ``baselines.lm.backends.attempt_seed`` makes,
    for the same reason.
    """
    control = [derive_seed(SEED_STREAM_PRODUCT, 7, "Q1", f"attempt{i}") for i in range(5)]
    assert control == [derive_seed(SEED_STREAM_PRODUCT, 7, "Q1", f"attempt{i}") for i in range(5)]
    # Queries and attempts stay independent; only the condition is excluded.
    assert len(set(control)) == 5
    assert control != [derive_seed(SEED_STREAM_PRODUCT, 7, "Q2", f"attempt{i}") for i in range(5)]


def test_round_robin_puts_every_plan_in_an_early_prefix():
    slots = roundrobin_slots(5, 10)
    assert len(slots) == 50
    assert [p for p, _ in slots[:5]] == [0, 1, 2, 3, 4], "slot order is plan-major, not round-robin"
    assert sorted({p for p, _ in slots[:10]}) == [0, 1, 2, 3, 4]
    assert slots[:10].count((0, 0)) == 1 and (0, 1) in slots[:10]
    # every (plan, product) exactly once
    assert len(set(slots)) == 50


def test_a_chain_shape_change_in_n_plans_refuses_the_prefix_comparison():
    assert_prefix_compatible((5, 10), (5, 2), 10)            # same n_plans: fine
    with pytest.raises(InferenceError, match="NUMBER OF PLANS"):
        assert_prefix_compatible((5, 10), (10, 10), 50)      # the K=50 -> K=100 default move


# ---------------------------------------------------------------------------------------------
# Chain behaviour
# ---------------------------------------------------------------------------------------------

def test_the_chain_spends_a_failed_plans_slots_without_calling_the_generator(renderer):
    be = ScriptedPlanBackend({"M3-R": [PLAN, "broken", PLAN],
                              "M3-M": ["<product>CCN</product>"] * 9})
    att, plans, _ = decode_chain(be, Q, renderer=renderer, decoding=STAND_IN_DECODING,
                                 n_plans=3, n_products=3, root_seed=5, condition_id="c")
    assert len(att) == 9, "the budget changed when a plan failed"
    failed = [a for a in att if a.status == ST_PLAN_MALFORMED]
    assert len(failed) == 3 and {a.plan_index for a in failed} == {1}
    assert sum(1 for c in be.calls if c["task"] == "M3-M") == 6
    assert all(a.product_rng_seed is not None for a in failed), (
        "a spent slot lost its seed, so the run cannot be replayed attempt-for-attempt")


def test_every_attempt_carries_its_plan_id_attempt_index_and_both_seeds(renderer):
    be = ScriptedPlanBackend({"M3-R": [PLAN, PLAN], "M3-M": ["<product>CCN</product>"] * 4})
    att, _, _ = decode_chain(be, Q, renderer=renderer, decoding=STAND_IN_DECODING,
                             n_plans=2, n_products=2, root_seed=5, condition_id="c")
    for i, a in enumerate(att):
        assert a.attempt_index == i
        assert a.plan_id and a.plan_index is not None
        assert a.plan_rng_seed and a.product_rng_seed
        assert a.product_slot_in_plan is not None


def test_a_chain_budget_that_does_not_match_its_shape_is_refused(tmp_path):
    cfg = RunConfig(run_id="x", methods=["M3"], queries_path=str(tmp_path / "q.jsonl"),
                    out_dir=str(tmp_path), budget=50, n_plans=5, n_products=4)
    be = ScriptedPlanBackend({"M3-R": [PLAN], "M3-M": ["<product>CCN</product>"]})
    from sarsmith_model.inference import run_method
    with pytest.raises(InferenceError, match="does not equal the budget"):
        run_method(be, [Q], "M3", cfg, renderer=PromptRenderer(None), decoding=STAND_IN_DECODING)


def test_m3_m_cannot_be_decoded_without_a_supplied_plan(renderer):
    """There is no direct fallback for the generator. It needs a plan or it does not run."""
    be = ScriptedPlanBackend({"M3-M": ["<product>CCN</product>"]})
    with pytest.raises(InferenceError, match="no direct fallback"):
        decode_direct(be, Q, METHODS["M3-M"], renderer=renderer, decoding=STAND_IN_DECODING,
                      budget=1, root_seed=1, condition_id="c")


# ---------------------------------------------------------------------------------------------
# Status classification
# ---------------------------------------------------------------------------------------------

def test_each_failure_mode_gets_its_own_native_status(renderer):
    be = ScriptedPlanBackend({"M1": ["<product>CCN</product>", "<product>bad(((</product>",
                                     "rambling prose", "", None]})
    att = decode_direct(be, Q, METHODS["M1"], renderer=renderer, decoding=STAND_IN_DECODING,
                        budget=5, root_seed=1, condition_id="c")
    assert [a.status for a in att] == [ST_OK, ST_UNPARSEABLE_SMILES, ST_UNPARSEABLE_OUTPUT,
                                      ST_EMPTY, ST_BACKEND_ERROR]
    assert att[1].product_smiles_raw is None, "an unusable structure rode on the attempt"
    assert att[1].raw_text == "<product>bad(((</product>", "the raw text was dropped"


def test_m0_is_the_frozen_backbone_with_no_adapter():
    for mid in ("M0-Y", "M0-HSY"):
        assert METHODS[mid].adapter is None
    assert METHODS["M0-Y"].task == "M1" and METHODS["M0-HSY"].task == "M2"
    assert METHODS["M0-Y"].expected_fields == ("product",)
    assert METHODS["M0-HSY"].expected_fields == ("hypothesis", "strategy", "product")


def test_the_two_m0_prompts_are_separate_methods(renderer):
    """Pooling 'answer with Y' and 'answer with H,S,Y' would average two different questions."""
    be = ScriptedPlanBackend({"M1": ["<product>CCN</product>"],
                              "M2": [f"{PLAN}<product>CCN</product>"]})
    a = decode_direct(be, Q, METHODS["M0-Y"], renderer=renderer, decoding=STAND_IN_DECODING,
                      budget=1, root_seed=1, condition_id="c")
    b = decode_direct(be, Q, METHODS["M0-HSY"], renderer=renderer, decoding=STAND_IN_DECODING,
                      budget=1, root_seed=1, condition_id="c")
    assert a[0].method_id != b[0].method_id
    assert a[0].generated_hypothesis is None and b[0].generated_hypothesis == "h"


# ---------------------------------------------------------------------------------------------
# Supplied reasoning: the diagnostic
# ---------------------------------------------------------------------------------------------

def test_supplied_reasoning_is_labelled_and_reports_its_disclosure(renderer):
    be = ScriptedPlanBackend({"M3-M": ["<product>CCOc1ccc(F)cc1</product>"] * 3})
    att, rep = decode_supplied_reasoning(
        be, Query(query_id="Q1", parent_smiles="CCOc1ccccc1", objective="g"),
        renderer=renderer, decoding=STAND_IN_DECODING,
        hypothesis="the para position is open",
        strategy="install a fluorine at the para position",
        product_smiles="CCOc1ccc(F)cc1", budget=3, root_seed=1, condition_id="c")
    assert METHODS["M3-M-supplied"].policy_disclosure.startswith("DIAGNOSTIC")
    assert all(a.generated_hypothesis is None for a in att), (
        "a SUPPLIED plan was recorded as a generated one")
    assert all("supplied reasoning" in a.note for a in att)
    assert rep["names_added_group"] is True and "fluor" in rep["matched_groups"]
    assert rep["any_disclosure"] is True


def test_literal_product_in_the_plan_is_caught():
    rep = disclosure_report("make it", "just make CCOc1ccc(F)cc1", "CCOc1ccc(F)cc1", "CCOc1ccccc1")
    assert rep["literal_product"] and rep["any_disclosure"]


def test_naming_a_group_the_parent_already_has_is_not_disclosure():
    rep = disclosure_report("keep the amide", "retain the existing amide",
                            "CC(=O)Nc1ccc(F)cc1", "CC(=O)Nc1ccccc1")
    assert not rep["names_added_group"], "an unchanged group was counted as giving the answer away"


def test_disclosure_aggregation_keeps_every_plan_in_the_denominator():
    agg = aggregate_disclosure([{"any_disclosure": True}, {"any_disclosure": False},
                                {"any_disclosure": False}, {}])
    assert agg["n"] == 4 and agg["rate_any_disclosure"] == 0.25


# ---------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------

def test_the_query_file_refuses_a_reference_field(tmp_path):
    p = tmp_path / "q.jsonl"
    p.write_text(json.dumps({"query_id": "Q1", "parent_smiles": "CCO", "objective": "g",
                             "product": "CCN"}) + "\n")
    with pytest.raises(InferenceError, match="query file is the model's INPUT"):
        load_queries(str(p))


def test_the_shipped_query_fixture_loads_and_carries_no_answers():
    qs = load_queries(os.path.join(FIXTURES, "dev_queries.jsonl"))
    assert len(qs) == 4
    assert {q.paper_id for q in qs} == {"PAPER_A", "PAPER_B", "PAPER_C"}
    for q in qs:
        r = q.record()
        assert r.hypothesis is None and r.strategy is None and r.product is None


def test_an_unknown_config_key_is_refused(tmp_path):
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps({"run_id": "x", "methods": ["M1"], "queries_path": "q",
                             "out_dir": "o", "tempreature": 0.9}))
    with pytest.raises(InferenceError, match="unknown configuration key"):
        RunConfig.load(str(p))


# ---------------------------------------------------------------------------------------------
# K-prefix stability, demonstrated
# ---------------------------------------------------------------------------------------------

def _pool():
    return {"M3-R": [PLAN, "<hypothesis>h2</hypothesis><strategy>s2</strategy>", "broken"],
            "M3-M": [f"<product>{s}</product>" for s in ("CCN", "CCC", "CCCl", "CCBr", "CCI")],
            "M1": [f"<product>{s}</product>" for s in ("CCN", "CCC", "CCCl", "CCBr", "CCI")]}


def test_a_direct_prefix_is_the_smaller_run_exactly(renderer):
    """prefix(10) of K=50 == a K=10 run, attempt for attempt. No shape depends on K."""
    big = decode_direct(SeedScriptedBackend(_pool()), Q, METHODS["M1"], renderer=renderer,
                        decoding=STAND_IN_DECODING, budget=50, root_seed=99, condition_id="c")
    small = decode_direct(SeedScriptedBackend(_pool()), Q, METHODS["M1"], renderer=renderer,
                          decoding=STAND_IN_DECODING, budget=10, root_seed=99, condition_id="c")
    assert [a.product_smiles_raw for a in big[:10]] == [a.product_smiles_raw for a in small]
    assert [a.product_rng_seed for a in big[:10]] == [a.product_rng_seed for a in small]
    assert len({a.product_smiles_raw for a in big}) > 1, (
        "the fake returned one string for every seed, so this proved nothing")


def test_a_chain_prefix_is_stable_while_n_plans_is_held_fixed(renderer):
    """5x10 truncated at 10 IS 5x2. The product seed is keyed to (plan, product)."""
    k50, _, _ = decode_chain(SeedScriptedBackend(_pool()), Q, renderer=renderer,
                             decoding=STAND_IN_DECODING, n_plans=5, n_products=10,
                             root_seed=99, condition_id="c")
    k10, _, _ = decode_chain(SeedScriptedBackend(_pool()), Q, renderer=renderer,
                             decoding=STAND_IN_DECODING, n_plans=5, n_products=2,
                             root_seed=99, condition_id="c")
    assert len(k50) == 50 and len(k10) == 10
    assert [a.product_smiles_raw for a in k50[:10]] == [a.product_smiles_raw for a in k10]
    assert [a.plan_index for a in k50[:10]] == [a.plan_index for a in k10]


def test_a_chain_prefix_is_NOT_stable_when_n_plans_changes(renderer):
    """The honest negative. 5x10 and 10x10 are different runs and the code says so.

    This is the Mol2Mol failure named rather than papered over: the default profile moves from
    5 plans at K=50 to 10 plans at K=100, so prefix(50) of the larger run is not the smaller run.
    """
    a, _, _ = decode_chain(SeedScriptedBackend(_pool()), Q, renderer=renderer,
                           decoding=STAND_IN_DECODING, n_plans=5, n_products=10,
                           root_seed=99, condition_id="c")
    b, _, _ = decode_chain(SeedScriptedBackend(_pool()), Q, renderer=renderer,
                           decoding=STAND_IN_DECODING, n_plans=10, n_products=10,
                           root_seed=99, condition_id="c")
    assert [x.plan_index for x in a[:50]] != [x.plan_index for x in b[:50]]
    with pytest.raises(InferenceError, match="NUMBER OF PLANS"):
        assert_prefix_compatible((5, 10), (10, 10), 50)


# ---------------------------------------------------------------------------------------------
# Real tokenizer, real (tiny, random) model
# ---------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def chemdfm_tokenizer():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("OpenDFM/ChemDFM-v2.0-14B", local_files_only=True)
    except Exception as exc:                                  # pragma: no cover - env dependent
        pytest.skip(f"pinned ChemDFM tokenizer not cached locally: {exc}")


def test_the_official_chat_template_is_what_the_prompt_goes_through(chemdfm_tokenizer):
    r = PromptRenderer(chemdfm_tokenizer, pocket_mode="none")
    text = r.render(autonomous_record(Q.record()), "M3-R")
    assert text.startswith("<|im_start|>system")
    assert text.endswith("<|im_start|>assistant\n")
    assert "INPUT SMILES: CCO" in text and "OBJECTIVE: improve potency" in text
    assert r.template_version == "chemdfm-official-v1"
    assert not r.is_stand_in


@pytest.mark.parametrize("smi", [
    "C[C@H](N)C(=O)O", "F/C=C/Br", "F/C=C\\Br", "[NH3+]CC([O-])=O", "c1cc[nH]c1",
    "[13CH4]", "O=S(=O)(N)c1ccc(Cl)cc1", "CC(C)(C)OC(=O)N1CC[C@@H](O)C1",
    "C1CC1Oc1ccc2ncccc2c1", "CCOc1ccc(cc1)C(=O)Nc1ccc(F)cc1",
])
def test_the_real_tokenizer_round_trips_the_chemistry_we_emit(chemdfm_tokenizer, smi):
    """Punctuation, rings, charges, slash direction, stereochemistry, isotopes."""
    from sarsmith_model.masking import assert_round_trip
    assert_round_trip(chemdfm_tokenizer, smi)
    assert_round_trip(chemdfm_tokenizer, f"<product>{smi}</product>")


def test_the_markers_are_existing_tokens_not_new_vocabulary(chemdfm_tokenizer):
    """No vocabulary additions, so no new embedding row has to be proven to train and reload."""
    from sarsmith_model.tasks import TAGS
    base = len(chemdfm_tokenizer)
    for open_t, close_t in TAGS.values():
        for t in (open_t, close_t):
            ids = chemdfm_tokenizer(t, add_special_tokens=False)["input_ids"]
            assert ids and chemdfm_tokenizer.decode(ids) == t
            assert all(i < base for i in ids)


@pytest.fixture(scope="module")
def tiny_model_id():
    """A real HF causal LM with RANDOM weights. Exercises the load path, not any chemistry."""
    mid = "hf-internal-testing/tiny-random-gpt2"
    try:
        from transformers import AutoConfig
        AutoConfig.from_pretrained(mid, local_files_only=True)
    except Exception as exc:                                  # pragma: no cover - env dependent
        pytest.skip(f"tiny stand-in model not cached locally: {exc}")
    return mid


def test_a_real_transformers_generate_call_runs_end_to_end(tiny_model_id):
    """The load-and-generate path, on CPU, against RANDOM weights.

    Its output is noise. What is being checked is that a prompt reaches ``generate``, that the
    result comes back as a ``GenerationResult``, and that an unparseable generation becomes a
    spent attempt rather than an exception -- the forty lines that a 14B checkpoint would
    otherwise be the first thing to exercise.
    """
    from sarsmith_model.inference import PeftAdapterBackend
    be = PeftAdapterBackend(tiny_model_id, device="cpu", local_files_only=True, is_stand_in=True)
    # The stand-in's tokenizer ships no chat template; PromptRenderer refuses one without a
    # template rather than letting transformers pick a default, so a ChatML template is set here
    # DELIBERATELY. It is the stand-in's, not ChemDFM's, and nothing from this run is comparable
    # with anything.
    be.tokenizer.chat_template = (
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
        "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    r = PromptRenderer(be.tokenizer, pocket_mode="none")
    att = decode_direct(be, Q, METHODS["M0-Y"], renderer=r, decoding=STAND_IN_DECODING,
                        budget=2, root_seed=3, condition_id="c")
    assert len(att) == 2
    assert all(a.status in (ST_OK, ST_UNPARSEABLE_OUTPUT, ST_UNPARSEABLE_SMILES, ST_EMPTY,
                            ST_BACKEND_ERROR) for a in att)
    assert all(a.backend_error == "" for a in att), [a.backend_error for a in att]
    assert be.checkpoint_for(None).endswith("+frozen")


def test_requesting_an_unconfigured_adapter_raises_rather_than_running_frozen(tiny_model_id):
    """A missing adapter must never run the backbone under the adapter's method id."""
    from sarsmith_model.inference import PeftAdapterBackend
    be = PeftAdapterBackend(tiny_model_id, device="cpu", local_files_only=True)
    with pytest.raises(InferenceError, match="no adapter path configured"):
        be.checkpoint_for("M1")


def test_the_adapter_is_part_of_the_checkpoint_id(tmp_path, tiny_model_id):
    """So the evaluator's one-checkpoint-per-method rule separates the arms by itself."""
    from sarsmith_model.inference import PeftAdapterBackend
    d1, d2 = tmp_path / "a1", tmp_path / "a2"
    for d, body in ((d1, "one"), (d2, "two-different-length")):
        d.mkdir()
        (d / "adapter_model.safetensors").write_text(body)
    be = PeftAdapterBackend(tiny_model_id, adapters={"M1": str(d1), "M2": str(d2)},
                            local_files_only=True)
    c1, c2 = be.checkpoint_for("M1"), be.checkpoint_for("M2")
    assert c1 != c2 and c1 != be.checkpoint_for(None)
    assert "+M1@" in c1 and "+M2@" in c2


def test_an_attached_arm_decodes_without_a_second_loading_policy(tiny_model_id):
    """``from_arm``: the training owner loads, this backend only decodes.

    Reloading the weights under a second policy would mean the scored run and the training gates
    ran different models under one name. Exercised here on the tiny random stand-in plus a real
    peft adapter, so the adapter-selection path is actually executed.
    """
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sarsmith_model.inference import PeftAdapterBackend

    tok = AutoTokenizer.from_pretrained(tiny_model_id, local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.chat_template = (
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
        "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    base = AutoModelForCausalLM.from_pretrained(tiny_model_id, local_files_only=True)
    cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["c_attn"],
                     task_type="CAUSAL_LM")
    model = get_peft_model(base, cfg, adapter_name="M1")
    model.add_adapter("M3-M", cfg)
    model.eval()

    be = PeftAdapterBackend.from_arm(model, tok, backbone_id="tiny@stand-in", device="cpu",
                                    adapter_checkpoints={"M1": "step0400", "M3-M": "step0400"},
                                    is_stand_in=True)
    assert be.attached and sorted(be._loaded) == ["M1", "M3-M"]
    assert be.checkpoint_for("M1") == "tiny@stand-in+M1@step0400"
    assert be.checkpoint_for(None) == "tiny@stand-in+frozen"
    with pytest.raises(InferenceError, match="not loaded on the attached model"):
        be.checkpoint_for("M2")

    r = PromptRenderer(tok, pocket_mode="none")
    # M1 through its adapter, M0 with every adapter disabled: both must run, neither may raise.
    for method in ("M1", "M0-Y"):
        att = decode_direct(be, Q, METHODS[method], renderer=r, decoding=STAND_IN_DECODING,
                            budget=1, root_seed=4, condition_id="c")
        assert att[0].backend_error == "", att[0].backend_error
    assert "+frozen" in decode_direct(
        be, Q, METHODS["M0-Y"], renderer=r, decoding=STAND_IN_DECODING, budget=1,
        root_seed=4, condition_id="c")[0].checkpoint


def test_the_attached_backend_refuses_an_adapter_it_does_not_hold(tiny_model_id):
    """A silently-missing adapter would report the frozen backbone under an arm's name."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sarsmith_model.inference import PeftAdapterBackend
    tok = AutoTokenizer.from_pretrained(tiny_model_id, local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    model = AutoModelForCausalLM.from_pretrained(tiny_model_id, local_files_only=True)
    be = PeftAdapterBackend.from_arm(model, tok, backbone_id="tiny", device="cpu",
                                    is_stand_in=True)
    r = PromptRenderer(tok, pocket_mode="none")
    # FAIL FAST, before a single attempt is spent: a missing adapter is a configuration error, not
    # an attempt outcome, and recording 50 failures per query for a typo wastes a run. What must
    # never happen is a scoreable attempt produced by the frozen backbone under an arm's name.
    with pytest.raises(InferenceError, match="not loaded on the attached model"):
        decode_direct(be, Q, METHODS["M1"], renderer=r, decoding=STAND_IN_DECODING,
                      budget=1, root_seed=1, condition_id="c")
    # M0 still decodes: it is SUPPOSED to be the frozen backbone.
    att = decode_direct(be, Q, METHODS["M0-Y"], renderer=r, decoding=STAND_IN_DECODING,
                        budget=1, root_seed=1, condition_id="c")
    assert att[0].checkpoint.endswith("+frozen")


# ---------------------------------------------------------------------------------------------
# untagged_valid_molecule: the detector's contract, pinned
# ---------------------------------------------------------------------------------------------
#
# The baselines owner imports this for their frozen-ChemDFM M0 path, so its boundary is now a
# SHARED definition and may not drift silently. It deliberately differs from their tier3
# `sole_candidate` fallback, which takes a lone parseable candidate from anywhere in the text:
# measured head to head, the two agree on a bare molecule and part on prose. They answer
# different questions -- "emitted a molecule and nothing else" versus "a molecule could be
# recovered from this output" -- and for a frozen control that emits bare SMILES they coincide.
# If this test starts failing because the prose cases now pass, the two M0 numbers have silently
# become incomparable.

@pytest.mark.parametrize("raw,expected,why", [
    ("CCOc1ccc(C(=O)Nc2ccccc2)cc1C<|im_end|>", True,
     "the real measured M0 step-0 output, template marker and all"),
    ("CCOc1ccccc1", True, "a bare valid SMILES"),
    ("  CCOc1ccccc1  ", True, "surrounding whitespace is not prose"),
    ("CCO", True, "a short molecule still counts; no minimum length"),
    ("<product>CCOc1ccccc1</product>", False, "a recognised tag disqualifies: wrong case"),
    ("<product>CCOc1ccccc1", False, "an unclosed tag is malformed, not untagged"),
    ("</product>", False, "a bare closing tag is still a tag"),
    ("Here is my answer: CCOc1ccccc1", False, "PROSE: not 'a molecule and nothing else'"),
    ("The analogue is CCOc1ccccc1 and it helps.", False, "prose on both sides"),
    ("not-a-molecule(((", False, "invalid chemistry"),
    ("", False, "empty"),
    ("<|im_end|>", False, "a marker alone leaves nothing"),
])
def test_the_untagged_detector_boundary_is_fixed(raw, expected, why):
    from sarsmith_model.decode import untagged_valid_molecule
    got = untagged_valid_molecule(raw)
    assert (got is not None) is expected, f"{why}: {raw!r} -> {got!r}"


def test_the_detector_returns_the_canonical_key_not_the_raw_string():
    """The count must be auditable and de-duplicable, which needs a canonical form."""
    from sarsmith_model.decode import untagged_valid_molecule
    from sarsmith_eval.molkey import accept_generated
    # Two spellings of one molecule must collapse to one key, else n_distinct_molecules lies.
    a = untagged_valid_molecule("CCOc1ccc(cc1)C(=O)Nc1ccccc1")
    b = untagged_valid_molecule("c1ccc(cc1)NC(=O)c1ccc(OCC)cc1")
    assert a is not None and b is not None and a == b, (
        "two spellings of the same molecule gave different keys; the distinct count would "
        "overstate how much chemistry came back")
    assert a == accept_generated("CCOc1ccc(cc1)C(=O)Nc1ccccc1").key


def test_stripping_markers_never_alters_chemistry():
    """The markers are the template's. A SMILES must survive stripping byte for byte."""
    from sarsmith_model.decode import strip_template_markers
    for smi in ("CCOc1ccc(cc1)C(=O)Nc1ccccc1", "C[C@H](N)C(=O)O", "[13CH4]", "CC(=O)[O-].[Na+]",
                "C1=CC=C(C=C1)/C=C/C(=O)O"):
        assert strip_template_markers(smi) == smi, f"{smi} was altered by marker stripping"
        assert strip_template_markers(smi + "<|im_end|>") == smi


# ---------------------------------------------------------------------------------------------
# Two correct rules composing: strict plan parsing x no-backfill
# ---------------------------------------------------------------------------------------------
#
# The baselines owner's composition finding, applied here. Theirs: a case-sensitive marker
# demotes a row to the tier-3 fallback, and the prose a missed marker leaves behind is precisely
# the text carrying extra molecule-shaped tokens, so the fallback then refuses it as ambiguous.
# Neither rule wrong alone; invisible from either rule's own tests, because each behaves exactly
# as specified on every input it was tested against.
#
# The same shape here. Strict plan parsing is right. No-backfill -- an invalid plan spends its
# assigned slots -- is right, and is what keeps a positional prefix an honest cross-section.
# Together, ONE miscased plan costs n_products attempts instead of one. Measured on the 5x10
# shape: four miscased plans spent forty slots.

QUERIES = os.path.join(FIXTURES, "dev_queries.jsonl")
_PLAN_GOOD = "<hypothesis>the back pocket is open</hypothesis><strategy>add a lipophile</strategy>"
_PLAN_MISCASED = "<HYPOTHESIS>the back pocket is open</HYPOTHESIS><STRATEGY>add a lipophile</STRATEGY>"
_PLAN_JUNK = "rambling with no fields at all"


def _POOL():
    """The seed-scripted pool, imported from the writer-bridge fixtures to avoid a second copy."""
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from test_writer_bridge import POOL
    return POOL


def _chain_run(tmp_path, plan_pool):
    from sarsmith_model.inference import RunConfig, infer
    cfg = RunConfig(
        run_id="chain", methods=["M3"], queries_path=QUERIES, out_dir=str(tmp_path / "r"),
        backend={"kind": "seed_scripted", "by_task": {
            "M3-R": plan_pool,
            "M3-M": ["<product>CCOc1ccc(cc1)C(=O)Nc1ccc(F)cc1</product>"]}},
        decoding="stand_in", budget=50, n_plans=5, n_products=10, root_seed=20261222,
        condition_id="p0_none", pocket_mode="none", parse_policy={"_default": "strict_tags"},
        k_values=[1, 10, 50], source="fixture")
    res = infer(cfg)
    return json.load(open(res["accounting_path"]))["M3"]


def test_a_miscased_plan_costs_ten_slots_not_one(tmp_path):
    """The amplification, as a measured number rather than an inference."""
    clean = _chain_run(tmp_path / "a", [_PLAN_GOOD])
    assert clean["n_malformed_plans"] == 0 and clean["failed_downstream_slots"] == 0

    one_bad = _chain_run(tmp_path / "b", [_PLAN_GOOD] * 4 + [_PLAN_MISCASED])
    n_bad = one_bad["n_malformed_plans"]
    assert n_bad > 0
    # Each malformed plan spends its whole product allocation. That is the composition.
    assert one_bad["failed_downstream_slots"] == n_bad * 10, (
        "a malformed plan must spend exactly its n_products slots; if this changes, either "
        "backfill crept in or the slot map no longer matches the declared shape")


def test_a_malformed_plan_that_named_its_fields_is_counted_apart_from_an_empty_one(tmp_path):
    """`n_malformed_plans` must not read as 'the planner produced nothing'."""
    acct = _chain_run(tmp_path, [_PLAN_GOOD] * 3 + [_PLAN_MISCASED, _PLAN_JUNK])
    block = acct["malformed_plans_naming_fields"]
    assert 0 < block["n"] < acct["n_malformed_plans"], (
        "near misses must be a SUBSET of the malformed plans, not all of them and not none")
    assert block["by_notation"] == {"tag_case_variant": block["n"]}
    assert block["slots_spent"] == block["n"] * 10
    assert block["amplification_vs_a_direct_arm"] == 10
    assert block["recovered_as_plans"] == 0, "a near-miss plan is counted, never used"
    assert "10x what the same slip costs a direct arm" in block["interpretation"]


def test_a_correctly_spelled_plan_is_never_a_near_miss(tmp_path):
    """Negative control: the diagnostic must not fire on compliant planning."""
    acct = _chain_run(tmp_path, [_PLAN_GOOD])
    assert acct["malformed_plans_naming_fields"]["n"] == 0
    assert acct["malformed_plans_naming_fields"]["slots_spent"] == 0
    # And genuine junk is not credited with naming anything.
    junk = _chain_run(tmp_path / "j", [_PLAN_JUNK])
    assert junk["n_malformed_plans"] > 0
    assert junk["malformed_plans_naming_fields"]["n"] == 0, (
        "a plan with no fields at all must not count as having named them")


# ---------------------------------------------------------------------------------------------
# EOS: the checkpoint disagrees with itself, and the tokenizer is the one that is right
# ---------------------------------------------------------------------------------------------
#
# The pinned ChemDFM tokenizer says eos = 151645 (<|im_end|>), which is what the chat template
# closes a turn with and the reason generation stops at all. The SAME checkpoint's config.json and
# generation_config.json both say 151643 (<|endoftext|>, which is also pad). Take the config's
# value and every attempt runs to the token limit, which reads as a bad model rather than a bad
# flag. The decoding profile records this choice too ("eos from tokenizer as the card does, NOT
# from the shipped generation_config.json"); this closes it from the inference end.

def test_the_eos_passed_to_generate_comes_from_the_tokenizer_not_the_model_config(tiny_model_id):
    """Spy on the kwargs: a config that disagrees must not win."""
    from sarsmith_model.inference import PeftAdapterBackend
    from sarsmith_eval.baselines.lm.decoding import BY_METHOD
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(tiny_model_id)
    tok.chat_template = (
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
        "{% endfor %}<|im_start|>assistant\n")
    model = transformers.AutoModelForCausalLM.from_pretrained(tiny_model_id)
    # The disagreement, reproduced: tokenizer and config name different EOS ids.
    tok.eos_token_id = 151645 if tok.eos_token_id is None else tok.eos_token_id
    model.config.eos_token_id = 151643
    model.generation_config.eos_token_id = 151643
    expected = tok.eos_token_id
    assert expected != 151643, "the fixture must actually reproduce a disagreement"

    seen = {}
    real = model.generate

    def spy(*a, **kw):
        seen.update(kw)
        return real(*a, **kw)

    model.generate = spy
    be = PeftAdapterBackend.from_arm(model, tok, backbone_id="tiny", adapter_checkpoints={},
                                     device="cpu", is_stand_in=True)
    be.generate("hello", decoding=BY_METHOD["stand_in"], seed=1, adapter=None)
    assert "eos_token_id" in seen, (
        "no eos_token_id reached generate; without it the model falls back to its own config "
        "(151643 here) and runs to the token limit on every attempt")
    got = seen["eos_token_id"]
    got = got if isinstance(got, int) else list(got)[0]
    assert got == expected, (
        f"eos {got} reached generate but the tokenizer says {expected}. The checkpoint's "
        "config.json and generation_config.json both declare <|endoftext|>; taking their value "
        "makes every attempt run to max_new_tokens and look like a bad model.")


def test_the_pinned_tokenizers_eos_is_im_end(chemdfm_tokenizer):
    """The fact the above depends on, asserted against the REAL pinned tokenizer."""
    assert chemdfm_tokenizer.eos_token_id == 151645, (
        f"pinned tokenizer eos is {chemdfm_tokenizer.eos_token_id}, not 151645")
    assert chemdfm_tokenizer.convert_ids_to_tokens(151645) == "<|im_end|>"


# ---------------------------------------------------------------------------------------------
# Truncation by OUR token budget, which costs ten slots when it lands on a plan
# ---------------------------------------------------------------------------------------------
#
# chemdfm_base reduces the model card's max_new_tokens from 1024 to 192 for run cost, recorded
# there as our change. A completion cut at 192 loses its closing tag and parses as malformed --
# and for a PLAN that spends its whole product allocation, unbackfilled. So our own run-cost
# setting can present as the planner failing, at n_products attempts a time. Same family as the
# case-sensitivity and untagged findings: our configuration read as the model's failure.

def test_a_real_backend_reports_hitting_our_token_limit(tiny_model_id):
    """The flag the rest of this depends on, from a real transformers generate call."""
    import dataclasses
    import transformers
    from sarsmith_model.inference import PeftAdapterBackend
    from sarsmith_eval.baselines.lm.decoding import BY_METHOD

    tok = transformers.AutoTokenizer.from_pretrained(tiny_model_id)
    tok.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}"
                         "<|im_end|>\n{% endfor %}<|im_start|>assistant\n")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token or "<|endoftext|>"
    model = transformers.AutoModelForCausalLM.from_pretrained(tiny_model_id)
    be = PeftAdapterBackend.from_arm(model, tok, backbone_id="tiny", adapter_checkpoints={},
                                     device="cpu", is_stand_in=True)
    dec = dataclasses.replace(BY_METHOD["stand_in"], max_new_tokens=8)
    g = be.generate("write a long answer", decoding=dec, seed=1, adapter=None)
    assert g.n_new_tokens == 8 and g.hit_token_limit is True, (
        f"generated {g.n_new_tokens} of {dec.max_new_tokens} and reported "
        f"hit_token_limit={g.hit_token_limit}")


class _TruncatingBackend:
    """Returns a completion cut mid-tag, exactly as a token limit would leave it."""
    is_stand_in = True
    checkpoint_id = "truncating-fake@0"

    def checkpoint_for(self, adapter):
        return f"{self.checkpoint_id}+{adapter or 'frozen'}"

    def generate(self, prompt, *, decoding, seed, adapter=None, task=None):
        from sarsmith_eval.baselines.lm.backends import GenerationResult
        # The closing tag never arrives, which is what truncation actually looks like.
        text = ("<hypothesis>the back pocket is open and the residue it exposes is"
                if task == "M3-R" else "<product>CCOc1ccc(cc1)C(=O)Nc1ccc(F")
        return GenerationResult(text=text, n_prompt_tokens=10,
                                n_new_tokens=decoding.max_new_tokens, hit_token_limit=True)


def test_a_truncated_plan_is_reported_as_our_budget_not_the_planners_failure(tmp_path):
    """The number that would otherwise read as 'the planner cannot produce a valid plan'."""
    from sarsmith_model.inference import (GenerationRun, METHODS, PromptRenderer, Query,
                                                accounting, decode_plans)
    from sarsmith_eval.baselines.lm.decoding import BY_METHOD

    class _Tok:
        chat_template = "x"
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            return "".join(m["content"] for m in msgs)
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": list(range(len(text.split())))}

    be = _TruncatingBackend()
    r = PromptRenderer(_Tok(), "none")
    q = Query(query_id="Q1", parent_smiles="CCO", objective="improve potency", paper_id="P1")
    plans = decode_plans(be, q, renderer=r, decoding=BY_METHOD["stand_in"], n_plans=2,
                         root_seed=1, planner_spec=METHODS["M3-R"])
    assert all(p.hit_token_limit for p in plans), "the flag did not reach the plan row"
    assert not any(p.ok for p in plans), "a plan cut mid-tag must not parse as valid"

    run = GenerationRun(method_id="M3", checkpoint="ck", condition_id="c", root_seed=1,
                        budget=20, attempts=[], plans=plans, shape=(2, 10))
    blk = accounting(run, n_queries=1)["truncated_by_our_token_budget"]
    assert blk["plans_truncated"] == 2
    assert blk["plans_truncated_and_unparseable"] == 2
    assert blk["slots_spent_by_truncated_plans"] == 20, (
        "two truncated plans on a 2x10 shape spend twenty slots; that multiplication is the "
        "whole reason this is reported separately from a product truncation")
    # The verdict states WHICH RULE it applied, so a reader is not left inferring it.
    v = blk["plans"]
    assert v["abort"] is True and v["panel"] == "gate", v
    assert "RAISE max_new_tokens AND RERUN" in v["verdict"], (
        "a truncated plan is an instruction to rerun, not a finding about the model")
    assert "ANY truncation aborts" in v["rule_applied"]
    assert v["task"] == "M3-R" and v["max_new_tokens"] == 256, (
        "the plan verdict must be reported against the PLANNER's task and budget")


def test_an_untruncated_run_reports_no_truncation(tmp_path):
    """Negative control: the block must not fire when the model finished on its own."""
    from sarsmith_model.inference import accounting
    acct = _chain_run(tmp_path, [_PLAN_GOOD])
    blk = acct["truncated_by_our_token_budget"]
    assert blk["plans_truncated"] == 0 and blk["products_truncated"] == 0
    assert blk["abort"] is False
    assert blk["products"]["abort"] is False and blk["plans"]["abort"] is False
    assert blk["products"]["verdict"].startswith("OK:")


# ---------------------------------------------------------------------------------------------
# Per-method generation budgets
# ---------------------------------------------------------------------------------------------
#
# chemdfm_base carries ONE max_new_tokens for every method, and these arms emit different amounts.
# The training owner measured gold completion lengths on 4,026 real corpus rows with the pinned
# tokenizer: over the profile's 192, M3-R exceeded 0.4% and M1/M3-M 0.5%, but M2 exceeded 8.1% --
# and M2 is the joint arm BEING COMPARED against the M3 chain. One attempt in twelve would have
# been cut mid-tag and scored malformed against exactly the arm the comparison is about.

def test_the_budget_follows_the_task_so_the_control_is_never_truncated_alone():
    """M0-HSY runs the M2 task and emits all three fields. It needs M2's room."""
    from sarsmith_model.inference import METHODS
    by_task = {m.method_id: (m.task, m.max_new_tokens) for m in METHODS.values()}
    assert by_task["M0-HSY"][1] == by_task["M2"][1], (
        "the frozen control on the joint prompt must get the joint arm's budget; truncating the "
        "CONTROL while its arm has room biases the comparison just as surely as the reverse")
    assert by_task["M0-Y"][1] == by_task["M1"][1]
    # And every method's budget comes from its task, so none can disagree with its own prompt.
    for mid, (task, budget) in by_task.items():
        same = [b for t, b in by_task.values() if t == task]
        assert set(same) == {budget}, f"{mid} disagrees with another method on task {task}"


def test_a_control_and_its_arm_share_a_decoding_fingerprint():
    """Matched arms must differ by their PROMPT, not by how they were decoded."""
    from sarsmith_model.inference import METHODS, decoding_for_method, resolve_decoding
    base = resolve_decoding("chemdfm_base")
    fp = {m: decoding_for_method(base, METHODS[m]).fingerprint() for m in METHODS}
    assert fp["M0-HSY"] == fp["M2"], "the control and its arm were decoded differently"
    assert fp["M0-Y"] == fp["M1"]
    # Methods emitting different field sets must NOT share one, or the record cannot show the
    # budgets differed at all.
    assert fp["M2"] != fp["M3-R"] != fp["M1"]
    assert fp["M5-M"] == fp["M3-M"] == fp["M5"]
    assert len(set(fp.values())) == 5, f"expected one fingerprint per task, got {set(fp.values())}"


def test_the_override_records_its_reason_in_the_fingerprinted_source():
    """A run must say WHY it was 384, not merely that it was."""
    from sarsmith_model.inference import METHODS, decoding_for_method, resolve_decoding
    base = resolve_decoding("chemdfm_base")
    d = decoding_for_method(base, METHODS["M2"])
    assert d.max_new_tokens == 384 and base.max_new_tokens == 192
    assert "192 -> 384" in d.source and "GATES.md" in d.source, (
        "the override must carry its measurement provenance into the record")
    assert base.source in d.source, "the profile's own source must survive, not be replaced"
    assert d.fingerprint() != base.fingerprint(), (
        "two runs at different budgets must never share a decoding fingerprint")
    # The frozen profile itself is untouched: it lives in the evaluator tree.
    assert resolve_decoding("chemdfm_base").max_new_tokens == 192


def test_the_chain_gives_each_stage_its_own_budget(tmp_path):
    """The planner needs 256 and the generator 192; one number would truncate the planner."""
    from sarsmith_model.inference import METHODS, decoding_for_method, resolve_decoding
    base = resolve_decoding("chemdfm_base")
    planner = decoding_for_method(base, METHODS[METHODS["M3"].planner])
    generator = decoding_for_method(base, METHODS["M3"])
    assert planner.max_new_tokens == 256 and generator.max_new_tokens == 192
    assert planner.fingerprint() != generator.fingerprint()


def test_no_override_leaves_the_profile_untouched():
    """A method whose budget already matches must not acquire a rewritten source."""
    from sarsmith_model.inference import METHODS, decoding_for_method, resolve_decoding
    base = resolve_decoding("chemdfm_base")
    same = decoding_for_method(base, METHODS["M1"])      # M1 wants 192, the profile's own value
    assert same is base, "an unchanged budget must return the profile itself, not a copy"
    assert same.fingerprint() == base.fingerprint()


# ---------------------------------------------------------------------------------------------
# The abort threshold: per task, two regimes, and the rule stated in the verdict
# ---------------------------------------------------------------------------------------------
#
# Set by the coordinator after I pointed out that an unqualified "abort on truncation" fires on
# three rows in four thousand. Corpus scale: abort above ~1%, the known tail, since the corpus
# maxima (527 and 607) sit far above their p99s. Gate panel: abort on ANY, since gold tops out at
# 71 against a 256 cap there -- and because 1-in-12 is 8.3%, which a 1% rule catches only by
# accident, while the same single row on a 200-query panel slips under it.

@pytest.mark.parametrize("n_bad,n_total,n_queries,abort,panel", [
    (0, 4000, 500, False, "corpus"),       # clean
    (3, 4000, 500, False, "corpus"),       # 0.075%: the known tail, NOT a rerun
    (40, 4000, 500, False, "corpus"),      # 1.0% exactly: at the threshold, not over it
    (41, 4000, 500, True, "corpus"),       # just over
    (325, 4000, 500, True, "corpus"),      # M2's 8.1%, the defect that prompted all this
    (0, 12, 12, False, "gate"),            # clean gate panel
    (1, 12, 12, True, "gate"),             # ONE truncation aborts the gate panel
    (1, 200, 12, True, "gate"),            # 0.5% by rate, still aborts: panel decides the rule
])
def test_the_abort_threshold_depends_on_the_panel_not_only_the_rate(
        n_bad, n_total, n_queries, abort, panel):
    from sarsmith_model.inference import _truncation_verdict
    v = _truncation_verdict(n_bad, n_total, n_queries)
    assert v["panel"] == panel, f"{n_queries} queries classified as {v['panel']}"
    assert v["abort"] is abort, (
        f"{n_bad}/{n_total} on a {panel} panel -> abort={v['abort']}, expected {abort}: "
        f"{v['verdict']}")


def test_the_verdict_states_which_rule_it_applied():
    """A reader must see the rule, not infer it from the number."""
    from sarsmith_model.inference import _truncation_verdict
    corpus = _truncation_verdict(3, 4000, 500)
    gate = _truncation_verdict(1, 12, 12)
    assert "corpus scale" in corpus["rule_applied"] and "1%" in corpus["rule_applied"]
    assert "gate panel" in gate["rule_applied"] and "ANY truncation" in gate["rule_applied"]
    # A nonzero count that does NOT abort must say so, or it reads as a silent pass.
    assert "known long tail, NOT a reason to rerun" in corpus["verdict"]
    assert corpus["threshold"] == 0.01 and gate["threshold"] == 0.0


def test_the_two_tasks_of_a_chain_are_never_pooled(tmp_path):
    """M2's 8.1% and M1's 0.5% averaged would describe neither; same for a chain's two stages."""
    from sarsmith_model.inference import METHODS
    acct = _chain_run(tmp_path, [_PLAN_GOOD])
    blk = acct["truncated_by_our_token_budget"]
    assert blk["plans"]["task"] == "M3-R" and blk["products"]["task"] != "M3-R", (
        "the planner and generator stages must be reported against their OWN tasks")
    assert blk["plans"]["max_new_tokens"] == METHODS["M3-R"].max_new_tokens
    assert blk["max_new_tokens"] == METHODS["M3"].max_new_tokens
    assert blk["plans"]["n_considered"] != blk["products"]["n_considered"], (
        "plans and products have different denominators; one pooled rate would hide both")


def test_a_truncated_value_can_never_parse_whatever_the_policy():
    """The invariant the training owner's abort rule rests on, pinned so it cannot be relaxed.

    Their driver counts a truncation that still parsed but does NOT abort on it, reasoning that
    the completion survived so our budget cost nothing. That is sound, and it is sound for one
    specific reason: THE CLOSING TAG IS THE SENTINEL. A value cut mid-content loses its closing
    tag and fails under every policy, so "parsed despite the cut" is positive evidence that the
    answer completed.

    If the parser is ever relaxed to recover unclosed output -- the recurring question about
    untagged-but-valid molecules -- that stops being true: a truncated SMILES would be scored as
    the model's answer, silently wrong rather than visibly failed, and their abort rule would have
    to change with it. This test is what fires if anyone tries.
    """
    from sarsmith_model.decode import (POLICY_STRICT, POLICY_TAGS_ANYWHERE, parse_completion)
    for policy in (POLICY_STRICT, POLICY_TAGS_ANYWHERE):
        cut = parse_completion("<product>CCOc1ccc(cc1)C(=O)Nc1ccc(F", ("product",), policy=policy)
        assert not cut.ok and "unclosed" in (cut.reason or ""), (
            f"under {policy} a value cut mid-content parsed as valid: {cut.reason!r}. A truncated "
            "answer must never be scorable as the model's answer.")
        # A second answer cut off is also unclosed, not a usable first answer.
        two = parse_completion("<product>CCOc1ccccc1</product>\n<product>CC", ("product",),
                               policy=policy)
        assert not two.ok
        # And the one shape that DOES parse despite a cut: landing after the final closing tag.
        done = parse_completion("<product>CCOc1ccccc1</product>", ("product",), policy=policy)
        assert done.ok, "a completion cut exactly at the closing tag is complete, not truncated"


def test_under_the_strict_policy_a_parsed_truncation_is_near_impossible():
    """Why their 'counted but not triggering' bucket should read ~0 on a strict run.

    Under strict_tags a complete answer followed by cut-off prose fails on text_outside_tags, so
    the only parsed truncation is a cut landing exactly after the final closing tag. Under
    tags_anywhere the same completion parses. A NONZERO parsed-truncation count on a strict run is
    therefore surprising rather than routine, and worth a look instead of a shrug.
    """
    from sarsmith_model.decode import (POLICY_STRICT, POLICY_TAGS_ANYWHERE, parse_completion)
    trailing = "<product>CCOc1ccccc1</product>\nThis analogue should improve pot"
    strict = parse_completion(trailing, ("product",), policy=POLICY_STRICT)
    anywhere = parse_completion(trailing, ("product",), policy=POLICY_TAGS_ANYWHERE)
    assert not strict.ok and "outside" in (strict.reason or "")
    assert anywhere.ok, "tags_anywhere exists precisely to tolerate prose outside the tags"


def test_a_slot_that_never_generated_is_not_in_the_truncation_denominator(tmp_path):
    """A slot whose plan failed cannot be truncated, so counting it dilutes the rate.

    Found while checking whether my truncation block and the training owner's count the same
    thing before the GPU run rather than after. Measured on this 5x10 chain: 40 of 200 scheduled
    slots never called the backend, and two truncations read as 1.0% over 200 (WITHIN the 1%
    threshold) versus 1.2% over 160 (OVER it). The denominator alone flips the verdict.
    """
    from sarsmith_model.inference import _truncation_verdict
    acct = _chain_run(tmp_path, [_PLAN_GOOD, _PLAN_GOOD, _PLAN_GOOD, _PLAN_GOOD, _PLAN_MISCASED])
    p = acct["truncated_by_our_token_budget"]["products"]
    assert p["n_attempts_scheduled"] == 200
    # THE INVARIANT, not a draw-dependent constant. SeedScriptedBackend hashes `task|seed|prompt`
    # to index its pool -- deliberately, "so a changed plan changes the output exactly as a real
    # model's would" -- so ANY prompt change reshuffles which slots draw the miscased plan. The
    # literals 40 and 160 were a property of one prompt text, and the output contract changed it:
    # the pool now yields 2 malformed plans rather than 4. What the test is actually about is
    # that a malformed plan spends its WHOLE product allocation and that those slots leave the
    # truncation denominator, which is a relationship and holds under any draw.
    n_bad = acct["n_malformed_plans"]
    assert n_bad > 0, "the fixture must still draw at least one malformed plan"
    assert p["n_slots_that_never_generated"] == n_bad * 10, (
        f"{n_bad} malformed plans on a 5x10 chain must spend {n_bad * 10} slots with no "
        f"generation call, got {p['n_slots_that_never_generated']}")
    assert p["n_considered"] == 200 - p["n_slots_that_never_generated"], (
        f"denominator is {p['n_considered']}, should exclude the "
        f"{p['n_slots_that_never_generated']} that never generated")
    assert "CALLED THE BACKEND" in p["denominator_note"]

    # The boundary this protects, stated as the numbers that differ.
    assert _truncation_verdict(2, 200, 500)["abort"] is False
    assert _truncation_verdict(2, 160, 500)["abort"] is True

    # Scoring rates still use the SCHEDULED budget: the two questions keep two denominators.
    assert acct["attempts_scheduled"] == 200
    assert acct["failed_downstream_slots"] == n_bad * 10


def test_a_run_where_nothing_generated_is_not_examinable_rather_than_clean(tmp_path):
    """Zero truncations out of zero generations is not a pass. Same shape as the prompt scan."""
    from sarsmith_model.inference import _truncation_verdict
    acct = _chain_run(tmp_path, [_PLAN_JUNK])          # every plan malformed
    p = acct["truncated_by_our_token_budget"]["products"]
    assert p["n_considered"] == 0 and p["n_slots_that_never_generated"] > 0
    assert p.get("not_examinable") is True
    assert "NOT EXAMINABLE" in p["verdict"] and "not a pass" in p["verdict"], (
        "a run with no completions must not report a clean truncation verdict")
    # A genuine zero out of a real denominator IS a pass, and must still read as one.
    assert _truncation_verdict(0, 160, 500)["verdict"].startswith("OK:")


def test_a_direct_arm_states_that_plans_do_not_apply_rather_than_omitting_them(tmp_path):
    """Three states, never two: not applicable, not examinable, and a measured zero.

    The training owner's cross-check reads `theirs['plans']['verdict']`, which would have raised
    KeyError the moment M2 joined it -- and M2 is the arm that truncates 8% of gold rows at the
    profile's budget, so it is the one most likely to be added. But the omission was the real
    defect: a missing key reads as "no plan truncations" when the truth is "no planning stage",
    and a consumer doing .get("plans", {}) gets a clean-looking False by luck.
    """
    import json
    from sarsmith_model.inference import RunConfig, infer
    shapes = {}
    for mid in ("M1", "M2", "M3"):
        out = tmp_path / mid
        cfg = RunConfig(run_id="x", methods=[mid], queries_path=str(QUERIES),
                        out_dir=str(out), backend={"kind": "seed_scripted", "by_task": _POOL()},
                        decoding="stand_in", budget=10, n_plans=5, n_products=2,
                        root_seed=20261222, condition_id="p0_none", pocket_mode="none",
                        parse_policy={"_default": "strict_tags"}, k_values=[1, 5, 10],
                        source="fixture")
        res = infer(cfg)
        acct = json.load(open(res["accounting_path"]))[mid]
        shapes[mid] = acct["truncated_by_our_token_budget"]

    for mid in ("M1", "M2", "M3"):
        assert "plans" in shapes[mid], f"{mid} omits the plans key; a consumer cannot tell why"
        assert "verdict" in shapes[mid]["plans"], f"{mid}'s plans block carries no verdict"

    assert shapes["M1"]["plans"]["not_applicable"] is True
    assert shapes["M2"]["plans"]["not_applicable"] is True
    assert "not a measurement of zero" in shapes["M1"]["plans"]["verdict"]
    # The chain has a REAL plan stage, so it must not claim the exemption.
    assert shapes["M3"]["plans"].get("not_applicable") is not True
    assert shapes["M3"]["plans"]["task"] == "M3-R"
    assert shapes["M3"]["plans"]["n_considered"] > 0


def test_not_applicable_and_not_examinable_are_different_states(tmp_path):
    """A direct arm has no plans by design; a chain whose plans all died is a problem."""
    acct = _chain_run(tmp_path, [_PLAN_JUNK])
    plans = acct["truncated_by_our_token_budget"]["plans"]
    assert plans.get("not_applicable") is not True, (
        "a chain whose plans all failed HAS a planning stage; exempting it would hide the failure")
    prod = acct["truncated_by_our_token_budget"]["products"]
    assert prod.get("not_examinable") is True
    assert prod.get("not_applicable") is not True, (
        "nothing generated is not the same as nothing to generate")


def test_a_zero_denominator_is_never_a_pass_at_the_verdict_level():
    """`0/0` read word-for-word identically to a genuine `0/160`.

    My block had a guard for the case where every slot failed upstream, but a run with NO attempts
    at all slipped past it into "OK: 0/0 (0.0%) ... within the 1% threshold". The guard belonged in
    the verdict function, which is the choke point every caller goes through -- products, plans,
    and whatever is added later.

    The two axes the training owner identified: whether a stage EXISTS (not_applicable) is
    separate from whether its output was EXAMINABLE (not_examinable). This is the second axis, and
    it must not be inferable from a rate of 0.0.
    """
    from sarsmith_model.inference import _truncation_verdict
    empty = _truncation_verdict(0, 0, 500)
    assert empty["not_examinable"] is True
    assert "THIS IS NOT A PASS" in empty["verdict"]
    assert empty["observed_rate"] is None and empty["threshold"] is None, (
        "a rate of 0.0 against a threshold invites the reader to conclude it passed; None is the "
        "only honest value when nothing was measured")
    assert empty["abort"] is False, "nothing to examine is not an abort either; it is unknown"

    # The negative control, without which this is just a gate nothing can pass.
    real = _truncation_verdict(0, 160, 500)
    assert real["verdict"].startswith("OK:") and real.get("not_examinable") is not True
    assert real["observed_rate"] == 0.0 and real["threshold"] == 0.01


def test_no_plans_supplied_is_not_the_same_as_plans_that_did_not_disclose():
    """Zero TRIALS gets None; zero disclosures across real trials gets 0.0.

    Applying the training owner's generalised rule -- a rate whose denominator is zero is None,
    never 0.0 -- to this module found one genuine gap and one false positive, and the false
    positive is the more useful half.

    GENUINE: aggregate_disclosure([]) returned a bare {"n": 0}. No vacuous flag, no rates, so a
    consumer doing .get("rate_any_disclosure", 0.0) read "nothing was disclosed" from an empty
    input.

    FALSE POSITIVE: I then switched the denominator from every supplied plan to only those with
    text, and a test named for the decision stopped me. An empty plan handed to the generator is a
    REAL TRIAL with a real outcome -- the generator was given nothing, which is a genuine
    non-disclosure. Dropping those plans would OVERSTATE the leak rate by discarding the ones that
    honestly did not leak. The zero-denominator rule is about zero trials, not zero characters.
    """
    from sarsmith_model.decode import aggregate_disclosure

    nothing = aggregate_disclosure([])
    assert nothing["n"] == 0 and nothing["vacuous"] is True
    assert nothing["rate_any_disclosure"] is None, "no trials means no rate, not a rate of zero"
    assert "NO PLANS WERE SUPPLIED" in nothing["note_vacuous"]

    # Real trials that did not disclose: a measured 0.0, NOT None.
    quiet = aggregate_disclosure([{"any_disclosure": False} for _ in range(4)])
    assert quiet["n"] == 4 and quiet["rate_any_disclosure"] == 0.0, (
        "four plans that did not leak is a measurement, and must not be erased into None")

    # Empty plans are still trials and still counted in the denominator.
    empties = aggregate_disclosure([{"plan_chars": 0} for _ in range(10)])
    assert empties["rate_any_disclosure"] == 0.0 and empties["vacuous"] is True, (
        "the rate is over every supplied plan, but a set with nothing examinable must still say "
        "the diagnostic was not exercised")


def test_echoing_a_salt_parents_body_is_a_parent_copy_not_a_novel_product():
    """Reproduced on devq_4d7ef6796133 (doc_16427), whose parent is a mesylate.

    A model echoing the parent's BODY canonicalises to the body alone, which never equals the
    disconnected parent's key -- so the echo scored ok=True, is_parent_copy=False: a valid, NOVEL
    product. Echoing the input is the degenerate mode the covalent programmes already measured
    ("mol1's top proposal is the input itself"), so on that one query the echo-the-input null was
    invisible, inflating valid_fraction and distinct_non_parent_yield for it.

    Nothing is desalted: the prompt still carries the salt exactly as the paper reported it. This
    only widens what counts as "the input back again" on the SCORING side.
    """
    from sarsmith_model.decode import check_product
    parent = ("CS(=O)(=O)O.C[C@]1(C(=O)N2CCOCC2)CO[C@H](c2nc(-c3ccc(F)cc3)"
              "c(-c3ccncc3)[nH]2)OC1")
    body = "C[C@]1(C(=O)N2CCOCC2)CO[C@H](c2nc(-c3ccc(F)cc3)c(-c3ccncc3)[nH]2)OC1"

    echo = check_product(body, parent)
    assert echo.ok is True, "the body IS a usable molecule; that was never the problem"
    assert echo.is_parent_copy is True, "echoing the input must not score as a novel product"
    assert echo.parent_copy_form == "principal_fragment", (
        "which form was echoed is recorded, because echoing a salt parent's body and echoing it "
        "verbatim are different model behaviours")

    # A real analogue of the same parent is still novel -- or this is a gate nothing can pass.
    analogue = check_product(body.replace("c3ccc(F)cc3", "c3ccc(Cl)cc3"), parent)
    assert analogue.ok is True and analogue.is_parent_copy is False

    # And a CONNECTED parent behaves exactly as before, with the form named.
    assert check_product("CCO", "CCO").parent_copy_form == "whole"
    assert check_product("CCN", "CCO").is_parent_copy is False


def test_a_dihydrochloride_parent_is_handled_as_three_fragments():
    """Asked for by the coordinator as a test rather than an inference.

    The shipped DrugAssist baseline's parent `Cl.Cl.O=C(...)` is THREE fragments with TWO
    counterions, and the sodium salt `...C(=O)[O-].[Na+]` puts the counterion second. Both must
    resolve to the organic species.
    """
    from sarsmith_model.decode import _parent_forms, check_product
    di = "Cl.Cl.O=C(Nc1ccc(NC2=NCCN2)cc1)c1ccc(NC2=NCCN2)cc1"
    body = "O=C(Nc1ccc(NC2=NCCN2)cc1)c1ccc(NC2=NCCN2)cc1"
    assert dict(_parent_forms(di))["principal_fragment"] == body
    echo = check_product(body, di)
    assert echo.is_parent_copy is True and echo.parent_copy_form == "principal_fragment"

    na = "O=C(O)/C=C/c1c(C(=O)[O-])[nH]c2cc(Cl)cc(Cl)c12.[Na+]"
    na_body = "O=C(O)/C=C/c1c(C(=O)[O-])[nH]c2cc(Cl)cc(Cl)c12"
    assert dict(_parent_forms(na))["principal_fragment"] == na_body, (
        "a counterion in SECOND position must not be taken for the species")
    assert check_product(na_body, na).is_parent_copy is True

    # FORMIC ACID IS A COUNTERION HERE -- reversed from what this test first asserted, on a rule.
    #
    # It first asserted the opposite, matching the panel's earlier publication. The data owner
    # then rebuilt the list from evidence: RDKit's SaltRemover ships 15 definitions and formate is
    # not among them, so every formate solvate was being filed as a likely extraction defect.
    # I asked for the rule before aligning, because matching their count by quietly editing my set
    # would have produced agreement without either of us deciding anything. They gave the rule, so
    # the change is theirs and the agreement is real.
    from sarsmith_model.writer_bridge import classify_disconnected
    solvate = classify_disconnected("O=CO.c1ccc(C(=O)NCCN)cc1")
    assert solvate["counterion_only"] is True, "formate is a counterion by the evidence-based list"
    assert solvate["species_fragment"] == "c1ccc(C(=O)NCCN)cc1"
    real = classify_disconnected("c1ccccc1CCN.c1ccc(C(=O)NCCN)cc1")
    assert real["counterion_only"] is False and real["n_substantive_fragments"] == 2


def test_every_parent_fragment_counts_as_the_input_coming_back():
    """A racemate written as two enantiomers has no spectator fragment.

    The principal-fragment rule assumed one real molecule plus spectators, which is the salt case.
    doc_46215's parent is a RACEMATE encoded as two enantiomer fragments, both 10 atoms, so max()
    broke the tie by position: echoing the first enantiomer was caught and echoing the second
    scored as a novel product. Echoing any piece of the input is echoing the input.
    """
    from sarsmith_model.decode import check_product
    rac = "N[C@@H]1C[C@H]1c1ccccc1.N[C@H]1C[C@@H]1c1ccccc1"
    for half in ("N[C@@H]1C[C@H]1c1ccccc1", "N[C@H]1C[C@@H]1c1ccccc1"):
        c = check_product(half, rac)
        assert c.is_parent_copy is True, f"echoing {half} must not score as novel"
    # A real analogue of the same parent is still novel.
    assert check_product("N[C@@H]1C[C@H]1c1ccc(F)cc1", rac).is_parent_copy is False


def test_a_counterion_is_identified_not_inferred_from_size():
    """Tartaric acid is bigger than a small drug, so size was never the property.

    Keying on the largest fragment assumed the counterion is the smaller piece. Tartaric acid is
    10 heavy atoms and beats ethoxybenzene's 8, so a genuine tartrate salt was reported with the
    DRUG as the unrecognised fragment. Same assumption as the [I-] bug pointed the other way --
    once measured by string length, once by atom count, wrong both times.
    """
    from sarsmith_model.writer_bridge import classify_disconnected
    tartrate = classify_disconnected("OC(=O)C(O)C(O)C(=O)O.CCOc1ccccc1")
    assert tartrate["counterion_only"] is True
    assert tartrate["species_fragment"] == "CCOc1ccccc1", (
        "the species is the fragment that is NOT a counterion, whatever its size")
    assert tartrate["largest_fragment"] != tartrate["species_fragment"], (
        "this is the case where size and identity disagree; if they stop disagreeing the test "
        "has stopped testing anything")

    # Formate adopted from the data owner's evidence-based list, so our reports agree.
    assert classify_disconnected("O=CO.c1ccc(C(=O)NCCN)cc1")["counterion_only"] is True

    # Their two genuine multi-component findings must still read as substantive.
    rac = classify_disconnected("N[C@@H]1C[C@H]1c1ccccc1.N[C@H]1C[C@@H]1c1ccccc1")
    assert rac["counterion_only"] is False and rac["n_substantive_fragments"] == 2
    appended = classify_disconnected("c1ccc(C(=N)N)cc1.CCOc1ccc(C(=O)NCCN)cc1")
    assert appended["counterion_only"] is False and appended["n_substantive_fragments"] == 2


def test_the_scoring_artifact_is_refused_as_an_input_file(tmp_path):
    """MEASURED DEFECT: the blocklist named reference_product; the artifact says products.

    The guard enumerated gold field names. DEV_QUERIES.json -- the artifact team-lead made
    authoritative for the primary dev comparison -- carries `reference_products` (plural) and
    `reference_plans`, neither of which was on the list, so feeding it one record was ACCEPTED.
    Gold never reached a prompt, but only because the constructor drops unknown fields: an
    incidental whitelist was doing the work the docstring credited to the check.
    """
    _why = _AC.skip_reason('data/covf_v93_panels')
    if _why:
        pytest.skip(_why)
    import json
    from sarsmith_model.inference import InferenceError, load_queries

    real = json.load(open("data/covf_v93_panels/DEV_QUERIES.json"))["queries"][0]
    assert "reference_products" in real, (
        "if the artifact stops carrying gold this test has stopped testing anything")

    p = tmp_path / "scoring_artifact.jsonl"
    p.write_text(json.dumps(real) + "\n")
    try:
        load_queries(str(p))
        raise AssertionError("the scoring artifact was accepted as an input file")
    except InferenceError as e:
        msg = str(e)
    assert "reference_products" in msg, "the refusal must name the offending field"
    assert "SCORING artifact" in msg, "and must say which file this is, since it is the obvious one"

    # The whitelist is the point: a gold field nobody thought to ban is still refused.
    novel = {"query_id": "q1", "parent_smiles": "CCO", "objective": "x",
             "the_answer_we_expect": "CCOC"}
    p2 = tmp_path / "novel_gold.jsonl"
    p2.write_text(json.dumps(novel) + "\n")
    try:
        load_queries(str(p2))
        raise AssertionError("an unenumerated gold field was accepted")
    except InferenceError:
        pass

    # A legitimate inputs-only record still loads, benign metadata included. `engine` is NOT
    # benign and was dropped from this record when it was ruled out of the projection: it labels
    # which records were hand-written, which is a handle on the record rather than an input.
    ok = {"query_id": "q1", "parent_smiles": "CCO", "objective": "x", "paper_id": "doc_1",
          "pair_uids": ["p"]}
    p3 = tmp_path / "inputs_only.jsonl"
    p3.write_text(json.dumps(ok) + "\n")
    assert len(load_queries(str(p3))) == 1


def test_there_is_no_silent_default_query_filename(tmp_path):
    """The default was "dev_queries.jsonl", a file that has never existed in this repo."""
    import json
    import subprocess
    from sarsmith_model.inference import InferenceError, load_covf_config

    cfg = json.load(open("configs/covf_dev_smoke.json"))
    assert not (cfg.get("infer") or {}).get("queries"), (
        "the smoke config relies on the default, which is why the default must not be a guess")
    out = subprocess.run(["git", "log", "--oneline", "-1", "--",
                          "data/covf_v93_panels/dev_queries.jsonl"],
                         capture_output=True, text=True)
    assert not out.stdout.strip(), "the old default names a file that was never published"

    p = tmp_path / "c.json"
    p.write_text(json.dumps(cfg))
    try:
        load_covf_config(str(p))
        raise AssertionError("a config with no queries path should not reach the backend")
    except InferenceError as e:
        assert "infer.queries" in str(e) and "SCORING artifact" in str(e)
    except Exception as e:                                             # noqa: BLE001
        raise AssertionError(f"failed on something other than the missing path: {e!r}")


def test_no_identifier_reaches_a_rendered_prompt():
    """paper_id is the highest-value MEMORISATION handle in this corpus, not merely non-gold.

    The R-arm work measured that longer training buys paper identification rather than
    specificity, and that 85.4% of an apparent specificity gap was paper identification. So a
    paper_id reaching a prompt is worse than an ordinary metadata leak, and "input-safe because
    it is not gold" is the wrong test.

    This passes today because render_prompt_body NAMES the fields it renders instead of iterating
    the record -- a whitelist by purpose, which is the same medicine as load_queries. The test
    exists for the realistic regression: someone making the renderer enumerate fields, at which
    point every identifier on the Record becomes prompt text and nothing else would notice.
    """
    from sarsmith_model.tasks import TASK_SPECS, Record, render_prompt_body

    canaries = {"paper_id": "PAPERIDCANARY999", "query_id": "QUERYIDCANARY888",
                "episode_uid": "EPISODECANARY777", "pair_uid": "PAIRCANARY666",
                "target_id": "TARGETCANARY555", "split": "SPLITCANARY444"}
    fields = set(Record.__dataclass_fields__)
    kw = {"parent_smiles": "CCO", "objective": "improve potency",
          "hypothesis": "h", "strategy": "s"}
    kw.update({k: v for k, v in canaries.items() if k in fields})

    checked = 0
    for task in TASK_SPECS:
        rec = Record(**{k: v for k, v in kw.items() if k in fields})
        try:
            body = render_prompt_body(rec, task)
        except Exception:                                              # noqa: BLE001
            continue
        checked += 1
        leaked = sorted(k for k, v in canaries.items() if v in body)
        assert not leaked, f"{task} rendered identifier(s) {leaked} into the prompt"
    assert checked >= 4, f"only {checked} tasks rendered; the canary covered almost nothing"


def test_provenance_labels_are_not_treated_as_benign_inputs():
    """`engine` says which records were hand-written -- a handle, like paper_id, not an input."""
    import json

    from sarsmith_model.inference import INPUT_BENIGN_FIELDS, InferenceError, load_queries
    assert "engine" not in INPUT_BENIGN_FIELDS and "source" not in INPUT_BENIGN_FIELDS

    import tempfile
    p = f"{tempfile.mkdtemp()}/q.jsonl"
    with open(p, "w") as fh:
        fh.write(json.dumps({"query_id": "q1", "parent_smiles": "CCO", "objective": "x",
                             "engine": "gpt"}) + "\n")
    try:
        load_queries(p)
        raise AssertionError("a provenance label was accepted as an input field")
    except InferenceError as e:
        assert "engine" in str(e)


def test_the_nested_and_flat_panels_build_the_same_query(tmp_path):
    """Two readers for one contract drift unless something pins them to each other."""
    import json

    from sarsmith_model.inference import load_queries

    flat = tmp_path / "flat.jsonl"
    flat.write_text(json.dumps({"query_id": "q1", "parent_smiles": "CCO",
                                "objective": "improve potency"}) + "\n")
    nested = tmp_path / "nested.json"
    nested.write_text(json.dumps([{"inputs": {"parent_smiles": "CCO",
                                              "objective": "improve potency"},
                                   "join_keys": {"query_id": "q1"}}]))

    a, = load_queries(str(flat))
    b, = load_queries(str(nested))
    assert a == b, (a, b)

    # THE ONE DELIBERATE ASYMMETRY, asserted so it is documented rather than discovered. A join
    # key other than query_id reaches the Query on the flat path (the plumbing panel ships
    # paper_id top-level) and NEVER on the nested path, where it stays in the artifact and
    # rejoins through query_id. The coordinator's brief asked for the nested guarantee and for
    # the flat panel to be left alone; those two together are exactly this difference.
    flat2 = tmp_path / "flat2.jsonl"
    flat2.write_text(json.dumps({"query_id": "q1", "parent_smiles": "CCO",
                                 "objective": "improve potency", "paper_id": "doc_1"}) + "\n")
    nested2 = tmp_path / "nested2.json"
    nested2.write_text(json.dumps([{"inputs": {"parent_smiles": "CCO",
                                               "objective": "improve potency"},
                                    "join_keys": {"query_id": "q1", "paper_id": "doc_1"}}]))
    c, = load_queries(str(flat2))
    d, = load_queries(str(nested2))
    assert c.paper_id == "doc_1"
    assert d.paper_id is None, "a nested join key other than query_id must not reach the Query"
    assert (c.query_id, c.parent_smiles, c.objective) == (d.query_id, d.parent_smiles, d.objective)


def test_an_undeclared_field_inside_inputs_is_refused(tmp_path):
    """The whitelist-by-purpose has to hold on BOTH readers or the new one is the way in."""
    import json

    from sarsmith_model.inference import InferenceError, load_queries

    for bad in ({"parent_smiles": "CCO", "objective": "x", "reference_products": ["CCOC"]},
                {"parent_smiles": "CCO", "objective": "x", "the_answer": "CCOC"},
                {"parent_smiles": "CCO", "objective": "x", "engine": "gpt"}):
        p = tmp_path / "n.json"
        p.write_text(json.dumps([{"inputs": bad, "join_keys": {"query_id": "q1"}}]))
        try:
            load_queries(str(p))
            raise AssertionError(f"accepted an undeclared input field: {sorted(bad)}")
        except InferenceError as e:
            assert "undeclared" in str(e), str(e)

    # And a record with no inputs object at all is refused rather than silently empty.
    p2 = tmp_path / "noinputs.json"
    p2.write_text(json.dumps([{"join_keys": {"query_id": "q1"}}]))
    try:
        load_queries(str(p2))
        raise AssertionError("accepted a record with no inputs")
    except InferenceError as e:
        assert "no `inputs`" in str(e)


def test_the_supplied_e1dev_panel_loads_and_carries_no_paper_id():
    """The blocker itself: this file refused with JSONDecodeError at line 1 column 2."""
    import os

    import pytest

    from sarsmith_model.inference import load_queries
    p = "data/e1dev_panel/supplied/E1Dev_inputs.json"
    if not os.path.isfile(p):
        pytest.skip("the supplied E1Dev panel is not in this checkout")
    qs = load_queries(p)
    assert len(qs) == 46, len(qs)
    assert all(q.query_id and q.parent_smiles and q.objective for q in qs)
    assert all(q.paper_id is None for q in qs), (
        "paper_id must be ABSENT from the loaded object, not merely unrendered")


def test_the_parse_policy_FALLBACK_is_uniform_not_only_the_shipped_configs():
    """The asymmetry was removed once and survived, because the guard covered one entry point.

    `STATUS.md` records it as "found and removed" and a test refuses any shipped CONFIG carrying
    a per-method parse policy. The hardcoded FALLBACK in RunConfig construction was never
    touched, so every run launched from CLI flags rather than a config file still handed M0-Y
    and M0-HSY `tags_anywhere` while the arms they are compared against got strict.

    A fix verified at one entry point, with the guard written at that same entry point, leaves
    every other path exactly as it was -- and the artifact saying "removed" is the part that
    makes it dangerous, because the next reader stops looking. This test covers the path the
    other one does not: a config with NO parse_policy at all.
    """
    import inspect

    from sarsmith_model import inference as I

    src = inspect.getsource(I)
    i = src.find("parse_policy=dict(inf.get(")
    assert i > 0, "the fallback construction moved; re-point this test at it"
    frag = src[i:i + 400]
    head = frag[:frag.find("\n", frag.find("),"))] if "),"  in frag else frag

    assert "tags_anywhere" not in head, (
        "the parse-policy FALLBACK names a per-method policy again:\n%s\n"
        "Identical primary parsing policies within a matched comparison is the requirement. A "
        "per-method default means a frozen arm and the trained arm it is compared against are "
        "read by two different parsers whenever a config omits parse_policy." % head)
    assert "POLICY_STRICT" in head, "the fallback must still name an explicit uniform default"


def test_a_resolved_config_can_answer_the_audit_without_the_output_file():
    """Three times in one day the resolved config could not answer what the audit asked.

    `k` was absent, so a 46 x 50 = 2,300 reconciliation had to read the OUTPUT file; the parse
    policy was absent entirely, so "identical primary parsing policy within a matched
    comparison" could not be checked resolved-config to resolved-config as specified. The test
    of this file is whether a reconciliation can be done FROM IT ALONE.
    """
    import json
    import os
    import subprocess
    import sys
    import tempfile

    import pytest

    repo = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    panel = os.path.join(repo, "data", "baselines", "smoke_nonbenchmark_queries.json")
    if not os.path.isfile(panel):
        pytest.skip("no query panel in this tree")
    d = tempfile.mkdtemp()
    subprocess.run(
        [sys.executable, "-m", "sarsmith_model.cli", "infer", "--frozen", "--method", "M0-Y",
         "--tasks", "M1", "--k", "7", "--run-dir", os.path.join(d, "r"), "--queries", panel,
         "--model", "/nonexistent-on-purpose"],
        capture_output=True, text=True, cwd=repo,
        env=dict(os.environ, PYTHONPATH=os.path.join(repo, "src")), timeout=600)
    cfg_path = os.path.join(d, "r", "resolved_config.json")
    assert os.path.isfile(cfg_path), "a run must write its resolved config even when it fails"
    cfg = json.load(open(cfg_path))

    assert cfg["k"] == 7, "the budget that governs the run must be IN the run's own config"
    assert cfg.get("parse_policy_resolved"), "the parse policy must be recorded to be comparable"
    assert "tags_anywhere" not in json.dumps(cfg["parse_policy_resolved"]), (
        "a per-method policy in a resolved config means a matched comparison is being read by "
        "two different parsers")
    # A default must not read as a declaration.
    assert cfg["flag_provenance"]["k"] == "declared_on_command_line"
    assert cfg["flag_provenance"]["budget_k"] == "parser_default_not_passed"
    assert cfg.get("output_contract_version"), "the prompt contract is part of a run's identity"


def test_a_string_or_empty_expected_is_refused_not_parsed():
    """`expected` is Sequence[str], and a bare str satisfies that hint while iterating CHARACTERS.

    Routed by the baselines owner from their own bug: `parse_completion(text, 'M2', ...)` parsed
    against the fields 'M' and '2' and returned the same error for every attempt -- 50/50 under
    both policies, clean and plausible and entirely fabricated. The training owner audited every
    caller on the surface and all pass tuples, so this guards recurrence rather than a live
    defect: the next caller who writes 'M2' would get a result that reads as a model problem
    rather than a call problem, which is the expensive kind of wrong.
    """
    from sarsmith_model.decode import ParsePolicyError, parse_completion
    text = "<hypothesis>h</hypothesis><strategy>s</strategy>"

    for bad in ("M2", b"M2"):
        try:
            parse_completion(text, bad, policy="strict_tags")
            raise AssertionError(f"accepted {bad!r} as a field sequence")
        except ParsePolicyError as e:
            assert "SEQUENCE" in str(e) and "single characters" in str(e), str(e)

    # THE WORSE CASE, found while testing the one above: an empty `expected` returned ok=True for
    # ANY text, because nothing was required and so nothing was missing -- a parse that examined
    # nothing, reporting success.
    try:
        parse_completion("literally anything", (), policy="strict_tags")
        raise AssertionError("an empty expected parsed as ok, having checked nothing")
    except ParsePolicyError as e:
        assert "vacuous" in str(e), str(e)

    # And the correct call is untouched.
    ok = parse_completion(text, ("hypothesis", "strategy"), policy="strict_tags")
    assert ok.ok is True, ok


class _TimedBackend:
    """Returns known timing so PROPAGATION can be asserted.

    Tests the plumbing from GenerationResult to Attempt and nothing else: **no number produced
    under a fake backend is a result about any model.** The point is that per-attempt timing
    reaches the record, not that any arm is fast.
    """
    is_stand_in = True
    checkpoint_id = "timed-fake@0"

    def __init__(self, n_new_tokens=37, runtime_s=1.25):
        self._n, self._r = n_new_tokens, runtime_s

    def checkpoint_for(self, adapter):
        return f"{self.checkpoint_id}+{adapter or 'frozen'}"

    def generate(self, prompt, *, decoding, seed, adapter=None, task=None):
        from sarsmith_eval.baselines.lm.backends import GenerationResult
        return GenerationResult(text="<product>CCO</product>", n_prompt_tokens=11,
                                n_new_tokens=self._n, runtime_s=self._r)


def _timed_attempts(backend, k=2):
    from sarsmith_model.inference import METHODS, PromptRenderer, Query, decode_direct
    from sarsmith_eval.baselines.lm.decoding import BY_METHOD

    class _Tok:
        chat_template = "x"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            return str(msgs)

    q = Query(query_id="q1", parent_smiles="CCO", objective="increase potency")
    spec = METHODS["M1"]
    return decode_direct(backend, q, renderer=PromptRenderer(_Tok()), spec=spec,
                         decoding=BY_METHOD["chemdfm_base"], budget=k, root_seed=7,
                         condition_id="timing-plumbing")


def test_per_attempt_tokens_and_runtime_reach_the_attempt_record():
    """Without this, tokens/s stays underivable and no throughput change can be verified."""
    attempts = _timed_attempts(_TimedBackend(n_new_tokens=37, runtime_s=1.25))
    assert attempts, "non-vacuity: the stub must actually produce attempts"
    for at in attempts:
        assert at.tokens == 37, at.tokens
        assert at.runtime == 1.25, at.runtime
        d = at.as_trace()
        assert d["tokens"] == 37 and d["runtime"] == 1.25


def test_a_genuine_zero_token_completion_is_stored_as_null_and_is_AMBIGUOUS():
    """The quirk is documented by a test rather than only by a comment.

    `tokens=(gen.n_new_tokens or None)` turns a real zero into null, so null means "no
    measurement OR zero" and cannot be read as either on its own. Left as-is deliberately:
    changing the population would not be additive. A consumer separates the cases with
    `status` and `raw_text`, and this test exists so the behaviour cannot change silently.
    """
    attempts = _timed_attempts(_TimedBackend(n_new_tokens=0, runtime_s=0.4))
    assert attempts
    for at in attempts:
        assert at.tokens is None, "a zero is stored as null -- see the artifact's timing_fields"
        assert at.runtime == 0.4, "runtime is unaffected, so the two are not both ambiguous"


def test_m5_independent_progressive_lineage(renderer):
    be = ScriptedPlanBackend({'P-H': ['<hypothesis>generatedH</hypothesis>']*4+['broken'],
                              'M5-S': ['<strategy>generatedS</strategy>']*8,
                              'M3-M': ['<product>CCN</product>']*16})
    attempts, plans, inputs = decode_chain(be, Q, renderer=renderer, decoding=STAND_IN_DECODING,
        n_plans=10, n_products=2, root_seed=5, condition_id='M5', spec=METHODS['M5'], keep_m_inputs=True)
    assert [p.hypothesis_index for p in plans] == list(range(5))*2
    assert [a.plan_index for a in attempts] == list(range(10))*2
    assert [i for i,a in enumerate(attempts) if a.status == ST_PLAN_MALFORMED] == [4,9,14,19]
    assert len(inputs)==8 and len(be.calls)==29
    assert all('generatedH' in c['prompt'] and 'generatedS' in c['prompt']
               for c in be.calls if c['task']=='M3-M')
    assert len(set(c['seed'] for c in be.calls))==29
