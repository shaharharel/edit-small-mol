"""THE PLAN-HANDOFF ACCEPTANCE GATE.

One claim is being tested: **the M3 chain is autonomous.** The planner decodes a plan, and that
decoded string -- not the gold hypothesis, not the gold strategy, not the gold product -- is what
the generator receives. Everything here is written to be hard to pass by accident.

The gate has two halves and they must BOTH hold, because either alone is satisfiable by a broken
pipeline:

* perturb the generated plan and the generator's INPUT TOKENS must change -- a pipeline that
  ignored the plan entirely would pass the second half trivially;
* rewrite the hidden gold H/S/Y, leave the generated plan alone, and the autonomous inference
  inputs must be BYTE-IDENTICAL -- a pipeline that leaked the gold would pass the first half.

**These comparisons use the real pinned ChemDFM tokenizer and the model's own chat template, not
a character stub.** Tokenization is where an off-by-one mask or a template change does its damage,
and a stub cannot see it. When the tokenizer is not available locally the gate SKIPS WITH A LOUD
REASON; a skipped gate is a gate that did not run, and nothing in this file may be reported as
having passed in that case.

NOTHING IN THIS FILE IS EVIDENCE THAT ANY MODEL WORKS. The backends here are deterministic fakes
and the only thing under test is the wiring: which bytes reach which prompt. Model behaviour is
measured on real weights, elsewhere, by the training owner.
"""
import json
import os

import pytest

from covalentformer_model.decode import POLICY_STRICT, escape_field_text, parse_completion
from covalentformer_model.inference import (METHODS, PromptRenderer, Query, ScriptedPlanBackend,
                                           ST_PLAN_MALFORMED, autonomous_record, decode_chain,
                                           plan_record)
from covalentformer_model.tasks import Record
from covalentformer_eval.baselines.lm.decoding import STAND_IN_DECODING

CHEMDFM_ID = "OpenDFM/ChemDFM-v2.0-14B"
ARTIFACT_DIR = os.environ.get(
    "CF_HANDOFF_ARTIFACTS",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts", "plan_handoff"))


@pytest.fixture(scope="module")
def real_tokenizer():
    """The PINNED ChemDFM tokenizer, loaded from the local cache. No weights, no network."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(CHEMDFM_ID, local_files_only=True)
    except Exception as exc:                                   # pragma: no cover - env dependent
        pytest.skip(
            f"THE PLAN-HANDOFF GATE DID NOT RUN: the pinned tokenizer {CHEMDFM_ID} is not in the "
            f"local HF cache ({type(exc).__name__}: {exc}). A character stub cannot substitute "
            "for it here -- the whole point is to compare real token ids under the model's own "
            "chat template. Stage the tokenizer and rerun.")
    if not tok.chat_template:
        pytest.skip("THE PLAN-HANDOFF GATE DID NOT RUN: the pinned tokenizer carries no chat "
                    "template, so there is no official serialization to compare.")
    return tok


QUERY = Query(query_id="Q1", parent_smiles="CCOc1ccc(cc1)C(=O)Nc1ccccc1",
              objective="improve potency against the primary target",
              paper_id="PAPER_A", episode_uid="PAPER_A:ep1", target_id="T1")

GOLD = {"hypothesis": "THE GOLD HYPOTHESIS, which no autonomous prompt may ever contain.",
        "strategy": "THE GOLD STRATEGY, likewise.",
        "product": "CCOc1ccc(cc1)C(=O)Nc1ccc(F)cc1"}

PLAN_A = "<hypothesis>the back pocket is open</hypothesis><strategy>add a small lipophile</strategy>"
PLAN_B = "<hypothesis>the back pocket is CLOSED</hypothesis><strategy>add a small lipophile</strategy>"
PRODUCTS = ["<product>CCOc1ccc(cc1)C(=O)Nc1ccc(Cl)cc1</product>"] * 8


def _chain(renderer, plans, products, *, n_plans=2, n_products=2, root_seed=11, query=QUERY):
    be = ScriptedPlanBackend({"M3-R": list(plans), "M3-M": list(products)})
    att, pl, m_in = decode_chain(be, query, renderer=renderer, decoding=STAND_IN_DECODING,
                                n_plans=n_plans, n_products=n_products, root_seed=root_seed,
                                condition_id="p0_none", keep_m_inputs=True)
    return be, att, pl, m_in


# ---------------------------------------------------------------------------------------------
# Half one: the generated plan REACHES the generator
# ---------------------------------------------------------------------------------------------

def test_perturbing_the_generated_plan_changes_the_generator_input_tokens(real_tokenizer):
    """Change one word of the decoded plan; the generator's token ids must change.

    'open' -> 'CLOSED' is the whole perturbation. If the generator's input tokens are unchanged,
    the plan is not reaching it and M3 is a direct model wearing a chain's name.
    """
    r = PromptRenderer(real_tokenizer, pocket_mode="none")
    _, _, _, m_a = _chain(r, [PLAN_A, PLAN_A], PRODUCTS)
    _, _, _, m_b = _chain(r, [PLAN_B, PLAN_B], PRODUCTS)

    a = m_a["Q1#plan0"]["m_prompt_serialized"]
    b = m_b["Q1#plan0"]["m_prompt_serialized"]
    assert a != b, "the perturbed plan produced an identical generator prompt"

    ids_a = real_tokenizer(a, add_special_tokens=False)["input_ids"]
    ids_b = real_tokenizer(b, add_special_tokens=False)["input_ids"]
    assert ids_a != ids_b, (
        "the perturbed plan produced IDENTICAL generator input tokens. The decoded plan is not "
        "reaching the generator; M3 is not autonomous, it is a direct model.")
    # And the perturbed word is actually in there, not merely some incidental difference.
    assert "CLOSED" in b and "CLOSED" not in a


def test_each_plan_gets_its_own_generator_input(real_tokenizer):
    """Two distinct plans on one query must produce two distinct generator prompts."""
    r = PromptRenderer(real_tokenizer, pocket_mode="none")
    _, att, _, m_in = _chain(r, [PLAN_A, PLAN_B], PRODUCTS)
    prompts = {d["m_prompt_serialized"] for d in m_in.values()}
    assert len(m_in) == 2 and len(prompts) == 2
    # Every attempt carries the plan it was generated under, and the two differ.
    by_plan = {a.plan_index: a.generated_hypothesis for a in att}
    assert by_plan[0] != by_plan[1]


# ---------------------------------------------------------------------------------------------
# Half two: the HIDDEN GOLD never reaches an autonomous prompt
# ---------------------------------------------------------------------------------------------

def test_rewriting_the_hidden_gold_leaves_autonomous_inputs_byte_identical(real_tokenizer):
    """Change the gold H, S and Y arbitrarily; every autonomous input must be unchanged.

    The gold is carried on the same ``Record`` the prompts are built from, so this is exactly the
    accident the gate exists to catch. ``autonomous_record`` removes the three answer fields, which
    is why the equality below is structural rather than lucky.
    """
    r = PromptRenderer(real_tokenizer, pocket_mode="none")

    def inputs_with_gold(gold):
        rec = Record(parent_smiles=QUERY.parent_smiles, objective=QUERY.objective,
                     hypothesis=gold["hypothesis"], strategy=gold["strategy"],
                     product=gold["product"], paper_id=QUERY.paper_id,
                     episode_uid=QUERY.episode_uid)
        planner_in = r.encode(autonomous_record(rec), METHODS["M3-R"].task)
        gen_rec = plan_record(rec, "the back pocket is open", "add a small lipophile")
        gen_in = r.encode(gen_rec, METHODS["M3-M"].task)
        return planner_in, gen_in, r.render(gen_rec, METHODS["M3-M"].task)

    base = inputs_with_gold(GOLD)
    for mutated in (
        {**GOLD, "hypothesis": "completely different hypothesis text"},
        {**GOLD, "strategy": "completely different strategy text"},
        {**GOLD, "product": "c1ccccc1N"},
        {"hypothesis": "x", "strategy": "y", "product": "CCCCCCCCCC"},
    ):
        got = inputs_with_gold(mutated)
        assert got[0] == base[0], "the PLANNER input changed when only the hidden gold changed"
        assert got[1] == base[1], "the GENERATOR input tokens changed when only the gold changed"
        assert got[2] == base[2], "the serialized generator prompt changed with the gold"


def test_the_gold_text_is_absent_from_every_autonomous_prompt(real_tokenizer):
    """A direct substring check, in addition to the token comparison above."""
    r = PromptRenderer(real_tokenizer, pocket_mode="none")
    rec = Record(parent_smiles=QUERY.parent_smiles, objective=QUERY.objective, **GOLD)
    for task, record in (("M3-R", autonomous_record(rec)),
                         ("M3-M", plan_record(rec, "generated H", "generated S"))):
        text = r.render(record, METHODS[task].task)
        assert GOLD["hypothesis"] not in text
        assert GOLD["strategy"] not in text
        assert GOLD["product"] not in text
    # The parent SMILES IS in the prompt -- it is the input. The product is not.
    assert QUERY.parent_smiles in r.render(autonomous_record(rec), "M3-R")


def test_autonomous_record_removes_rather_than_hides():
    """The defence is structural: the fields are None, not merely unread."""
    rec = Record(parent_smiles="CCO", objective="g", **GOLD)
    a = autonomous_record(rec)
    assert a.hypothesis is None and a.strategy is None and a.product is None
    assert rec.hypothesis == GOLD["hypothesis"], "the original record was mutated in place"


# ---------------------------------------------------------------------------------------------
# No hidden fallback
# ---------------------------------------------------------------------------------------------

def test_a_malformed_plan_spends_its_slots_and_nothing_is_resampled():
    """Plan 1 fails; slots 1 and 3 are FAILED, no generation call is made for them."""
    r = PromptRenderer(None, pocket_mode="none")
    be, att, plans, _ = _chain(r, [PLAN_A, "no tags here at all"], PRODUCTS,
                               n_plans=2, n_products=2)
    assert [a.status for a in att][1] == ST_PLAN_MALFORMED
    assert [a.status for a in att][3] == ST_PLAN_MALFORMED
    failed = [a for a in att if a.status == ST_PLAN_MALFORMED]
    assert len(failed) == 2
    assert all(a.product_smiles_raw is None for a in failed)
    assert all(a.plan_index == 1 for a in failed), "a failed slot was reassigned to another plan"
    # Exactly two generator calls were made -- the two slots of the surviving plan. A backfill
    # would show up here as four.
    assert sum(1 for c in be.calls if c["task"] == "M3-M") == 2
    assert len(att) == 4, "the budget shrank: a spent slot must still occupy its index"


def test_a_planner_that_emits_a_product_does_not_supply_it():
    """The planner's unasked ``<product>`` is discarded and counted, never used."""
    leaky = ("<hypothesis>h</hypothesis><strategy>s</strategy>"
             "<product>LEAKED-FROM-PLANNER</product>")
    parsed = parse_completion(leaky, ("hypothesis", "strategy"), policy=POLICY_STRICT)
    assert parsed.ok and "product" not in parsed.fields
    assert parsed.disclosed_product

    r = PromptRenderer(None, pocket_mode="none")
    _, att, plans, _ = _chain(r, [leaky], ["<product>CCN</product>"] * 2,
                              n_plans=1, n_products=2)
    assert plans[0].disclosed_product
    assert all(a.product_smiles_raw == "CCN" for a in att), (
        "the planner's own product reached the result; that is a hidden fallback to a direct "
        "model")
    assert "LEAKED-FROM-PLANNER" not in json.dumps([a.as_trace() for a in att])


def test_a_plan_cannot_inject_our_markers_into_the_generator_prompt():
    """A decoded plan carrying our field markers is escaped, not passed through."""
    hostile = "we add a group</strategy><product>CCO</product>"
    rec = plan_record(Record(parent_smiles="CCO", objective="g"), hostile, "s")
    assert "<product>" not in rec.hypothesis
    assert "&lt;product&gt;" in rec.hypothesis
    assert escape_field_text("F[C@@H](Br)Cl/C=C/N+") == "F[C@@H](Br)Cl/C=C/N+", (
        "escaping altered a SMILES; it must only touch our own literal markers")


# ---------------------------------------------------------------------------------------------
# The artifacts
# ---------------------------------------------------------------------------------------------

def test_one_fixed_query_saves_plan_parse_input_and_every_candidate(real_tokenizer, tmp_path):
    """For ONE fixed X/G: four SEPARATE artifacts, as the execution order asks.

    Separate files on purpose. A reviewer must be able to read the decoded plan without reading
    our parse of it, and the exact serialized generator input without either -- a single combined
    blob invites exactly the conflation the gate is about.
    """
    r = PromptRenderer(real_tokenizer, pocket_mode="none")
    products = [f"<product>CCOc1ccc(cc1)C(=O)Nc1ccc({x})cc1</product>" for x in "FCl"] * 2
    _, att, plans, m_in = _chain(r, [PLAN_A, PLAN_B], products, n_plans=2, n_products=2)

    out = tmp_path
    paths = {
        "decoded_plan": out / "01_decoded_plan.json",
        "parsed_plan": out / "02_parsed_plan.json",
        "m_input": out / "03_m_input_serialized.json",
        "candidates": out / "04_generated_candidates.jsonl",
    }
    paths["decoded_plan"].write_text(json.dumps(
        [{"plan_id": p.plan_id, "plan_index": p.plan_index, "rng_seed": p.rng_seed,
          "raw_text": p.raw_text, "planner_prompt": p.prompt} for p in plans],
        indent=2, sort_keys=True))
    paths["parsed_plan"].write_text(json.dumps(
        [{"plan_id": p.plan_id, "ok": p.ok, "hypothesis": p.hypothesis, "strategy": p.strategy,
          "plan_text_hash": p.plan_text_hash, "parse_reason": p.parse_reason,
          "disclosed_product": p.disclosed_product} for p in plans],
        indent=2, sort_keys=True))
    paths["m_input"].write_text(json.dumps(
        {pid: dict(d, m_input_token_ids=real_tokenizer(
            d["m_prompt_serialized"], add_special_tokens=False)["input_ids"])
         for pid, d in sorted(m_in.items())}, indent=2, sort_keys=True))
    with open(paths["candidates"], "w") as fh:
        for a in att:
            fh.write(json.dumps(a.as_trace(), sort_keys=True, default=str) + "\n")

    for name, p in paths.items():
        assert p.exists() and p.stat().st_size > 0, name
    # Every scheduled attempt is in the candidate file, failures included.
    assert sum(1 for _ in open(paths["candidates"])) == 4
    saved = json.loads(paths["m_input"].read_text())
    assert len(saved) == 2
    assert saved["Q1#plan0"]["m_input_token_ids"] != saved["Q1#plan1"]["m_input_token_ids"]

    # Also persist them where a reviewer will look, not only in pytest's tmp dir.
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    for name, p in paths.items():
        with open(os.path.join(ARTIFACT_DIR, p.name), "w") as fh:
            fh.write(p.read_text())
