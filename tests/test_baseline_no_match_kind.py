"""The uncovered/inconsistent split must survive the writer.

WHY THIS FILE EXISTS. ``rules.py`` computes ``Attempt.no_match_kind`` precisely so that the two
very different facts wearing the ``no_match`` status stay apart:

    uncovered     the vocabulary offered NOTHING for this parent -- vocabulary coverage
    inconsistent  the vocabulary offered something and execution then rejected the product -- ours

Its docstring says the field is "recorded on the attempt rather than re-derived downstream",
because it HAD been re-derived downstream from ``n_applicable_transforms > 0`` by each consumer
separately. The field was then dropped by ``writers._RAW_FIELDS``, which did not list it, so it
reached neither the prediction row nor the raw log and every consumer went back to re-deriving it.

MEASURED CONSEQUENCE, on the stored 48-query x 50-attempt rule streams: all 420 ``no_match``
attempts had at least one applicable transform, so every one of them was INCONSISTENT and none was
UNCOVERED -- while the shipped accounting reported a flat ``no_match: 420``, which a reader takes
for vocabulary coverage. The number was not wrong; it was unreadable, and the field that made it
readable existed and was being thrown away.

These tests fail on the pre-fix writer.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from covalentformer_eval.baselines import rules, writers          # noqa: E402


def _attempt(idx, status, kind="", n_applicable=0, note=""):
    return {"query_id": "q_test", "method_id": "random_edit", "checkpoint": "vocab/test@abc",
            "condition_id": "direct", "seed": 1, "attempt_index": idx, "status": status,
            "no_match_kind": kind, "n_applicable_transforms": n_applicable, "note": note}


def _stream(budget=4):
    return writers.PredictionStream(method_id="random_edit", checkpoint="vocab/test@abc",
                                    condition_id="direct", seed=1, budget=budget)


def test_no_match_kind_reaches_the_raw_log():
    """The field is on the attempt; it must be on the raw row too."""
    s = _stream()
    s.add(_attempt(0, rules.STATUS_NO_MATCH, rules.NO_MATCH_UNCOVERED, 0))
    s.add(_attempt(1, rules.STATUS_NO_MATCH, rules.NO_MATCH_INCONSISTENT, 7,
                   "atoms_not_conserved:expected_20_got_19"))
    s.add(_attempt(2, rules.STATUS_OK, "", 7))
    s.add(_attempt(3, rules.STATUS_INVALID, "", 7, "product_invalid:KekulizeException"))
    raw = s._raw
    assert raw[0]["no_match_kind"] == rules.NO_MATCH_UNCOVERED
    assert raw[1]["no_match_kind"] == rules.NO_MATCH_INCONSISTENT


def test_no_match_kind_never_reaches_a_scored_row():
    """It is a diagnostic. A prediction row carries the contract and nothing else."""
    s = _stream()
    s.add(_attempt(0, rules.STATUS_NO_MATCH, rules.NO_MATCH_INCONSISTENT, 7))
    assert "no_match_kind" not in s._rows[0]


def test_accounting_splits_no_match_by_kind():
    """A summed `no_match` cannot say whose defect it is, so the split is reported beside it."""
    s = _stream()
    s.add(_attempt(0, rules.STATUS_NO_MATCH, rules.NO_MATCH_UNCOVERED, 0))
    s.add(_attempt(1, rules.STATUS_NO_MATCH, rules.NO_MATCH_INCONSISTENT, 7))
    s.add(_attempt(2, rules.STATUS_NO_MATCH, rules.NO_MATCH_INCONSISTENT, 3))
    s.add(_attempt(3, rules.STATUS_OK, "", 7))
    acct = s.accounting()
    assert acct["by_native_status"]["no_match"] == 3
    assert acct["no_match_by_kind"] == {rules.NO_MATCH_INCONSISTENT: 2,
                                        rules.NO_MATCH_UNCOVERED: 1}
    # The split must reconcile against the status count, or it is a second, disagreeing number.
    assert sum(acct["no_match_by_kind"].values()) == acct["by_native_status"]["no_match"]


def test_unlabelled_no_match_is_named_not_folded():
    """A generator that did not say is a gap in the generator, not a third cause.

    Folding it into either bucket would attribute a defect to whichever side the fold chose.
    """
    s = _stream(budget=2)
    s.add(_attempt(0, rules.STATUS_NO_MATCH, "", 7))        # kind missing
    s.add(_attempt(1, rules.STATUS_NO_MATCH, rules.NO_MATCH_UNCOVERED, 0))
    acct = s.accounting()
    assert acct["no_match_by_kind"] == {rules.NO_MATCH_UNCOVERED: 1, "unlabelled": 1}


def test_no_split_reported_when_there_is_no_no_match():
    """An absent key, not a zeroed one: a stream with no no_match has nothing to split."""
    s = _stream(budget=1)
    s.add(_attempt(0, rules.STATUS_OK, "", 7))
    assert s.accounting()["no_match_by_kind"] is None


def test_rules_labels_every_no_match_it_emits():
    """The generator side of the invariant: rules.generate never emits an unlabelled no_match."""
    from covalentformer_eval.baselines.vocabulary import (Transform, TransformVocabulary,
                                                          VocabularyProvenance)
    # A vocabulary offering only a Br->I swap. Ethanol has no bromine, so nothing applies and
    # every attempt is UNCOVERED -- the one case that genuinely is the vocabulary's coverage.
    vocab = TransformVocabulary(
        [Transform(before="[1*]Br", after="[1*]I", attach="C", n_papers=1, n_pairs=1,
                   papers=frozenset({"doc_x"}))],
        VocabularyProvenance(partition="provisional_development", n_transforms=1))
    atts = rules.generate(vocab, "CCO", query_id="q_test", method="random_edit",
                          condition="direct", seed=1, k=3)
    assert [a.status for a in atts] == [rules.STATUS_NO_MATCH] * 3
    assert {a.no_match_kind for a in atts} == {rules.NO_MATCH_UNCOVERED}
    assert {a.n_applicable_transforms for a in atts} == {0}


def test_stored_streams_agree_with_the_reconstruction():
    """The post-hoc reconstruction shipped with the v3 package must match the rule it claims.

    The stored streams predate the fix, so their raw log has no ``no_match_kind``. The package
    ships a reconstruction derived from ``n_applicable_transforms``; this asserts the two
    definitions agree where both exist, so the reconstruction is the same quantity the writer now
    records and not a second, similar one.
    """
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_path = os.path.join(repo, "data", "baselines", "e2e_rules", "raw_log.jsonl")
    if not os.path.exists(raw_path):
        pytest.skip("stored rule stream not present in this checkout")
    n_no_match = n_inconsistent = n_uncovered = 0
    with open(raw_path) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("native_status") != "no_match":
                continue
            n_no_match += 1
            if (r.get("n_applicable_transforms") or 0) > 0:
                n_inconsistent += 1
            else:
                n_uncovered += 1
    assert n_no_match == 420, n_no_match
    # The finding itself, pinned: not one of the 420 was the vocabulary running out of options.
    assert n_uncovered == 0
    assert n_inconsistent == 420


def test_the_field_is_declared_in_RAW_FIELDS_not_merely_present_in_one_row():
    """Guard the DECLARATION, not just the behaviour.

    Requested by team-lead 2026-12-25, and the reason is specific: this field's docstring in
    ``rules.py`` ALREADY claimed the split was recorded on the attempt rather than re-derived
    downstream, while ``writers._RAW_FIELDS`` silently did not list it. The claim and the code
    had drifted apart, and every test above would still pass if someone special-cased
    ``no_match_kind`` into a single row while leaving the declared schema wrong again.

    So this asserts the schema itself.
    """
    assert "no_match_kind" in writers._RAW_FIELDS, (
        "no_match_kind must be DECLARED in writers._RAW_FIELDS. The raw log's schema is what "
        "makes the uncovered-versus-inconsistent split durable; a row that happens to carry the "
        "field is not the same guarantee.")
    assert "no_match_kind" not in writers._CONTRACT_FIELDS, (
        "it must NOT be a contract field: a scored row carries REQUIRED_FIELDS and "
        "OPTIONAL_FIELDS only, and the kind is diagnostic.")


def test_the_docstring_claim_and_the_schema_cannot_drift_apart_again():
    """The pairing the previous defect broke: rules.py promises it, writers.py must deliver it."""
    from covalentformer_eval.baselines import rules
    doc = (rules.Attempt.__doc__ or "") + (getattr(rules, "__doc__", "") or "")
    if "no_match_kind" in doc:
        assert "no_match_kind" in writers._RAW_FIELDS, (
            "rules.py documents no_match_kind as recorded on the attempt, so the writer must "
            "declare it. This exact pair is what came apart before.")


# -------------------------------------------------------------------------------------------
# The asked-for marker is matched without regard to case.
# -------------------------------------------------------------------------------------------

def test_the_product_marker_is_matched_without_regard_to_case():
    """Measured defect, 2026-12-25, on 500 real DrugAssist attempts.

    The prompt asks for `PRODUCT: <SMILES>` and the marker was matched case-SENSITIVELY. Of the
    100 accepted rows that fell through to the tier-3 fallback, 94 carried the field and
    differed only in case (`Product:` x92, `product:` x2); only 6 genuinely had no marker. The
    fallback rate was therefore reporting our regex rather than the model's instruction-
    following -- and worse, 20 further rows were rejected outright, because tier 3 demands a
    sole candidate and the prose around a missed marker offers more than one.
    """
    from covalentformer_eval.baselines.lm.parsing import parse_generation, TIER_MARKER

    for spelling in ("PRODUCT:", "Product:", "product:", "PrOdUcT:"):
        p = parse_generation("STRATEGY: swap a halogen.\n%s CCOc1ccccc1" % spelling)
        assert p.tier == TIER_MARKER, (
            "%r must reach tier 1: the prompt never said the case was load-bearing, and a "
            "case-sensitive match reports our regex as the model's failure" % spelling)
        assert p.status == "ok", spelling
        assert p.smiles, spelling


def test_a_quoted_marked_product_is_still_tier_one():
    """The real model writes `Product: "CCO"`. Quotes must not demote a compliant answer."""
    from covalentformer_eval.baselines.lm.parsing import parse_generation, TIER_MARKER
    p = parse_generation('Strategy: substitute.\n\nProduct: "CCOc1ccccc1"')
    assert p.tier == TIER_MARKER and p.status == "ok", (p.tier, p.status, p.reason)


def test_a_generation_with_no_marker_at_all_is_still_not_tier_one():
    """The fix must not turn the fallback into a universal accept -- 6 of the 100 really had
    no marker, and those must stay out of tier 1."""
    from covalentformer_eval.baselines.lm.parsing import parse_generation, TIER_MARKER
    p = parse_generation('START: "CCOc1ccccc1"')
    assert p.tier != TIER_MARKER, "nothing here is a product marker"


def test_a_miscased_marker_with_noisy_prose_is_not_lost_to_two_rules_composing():
    """The exact shape of the twenty products the old path discarded.

    Neither rule was wrong alone. Matching the marker exactly is defensible; requiring tier 3 to
    see a SOLE candidate is deliberate, because choosing among several would be the selection
    this module refuses. They composed: a miscased marker demoted the row to the fallback, and
    the prose the missed marker left behind is exactly the text carrying extra candidate tokens,
    so the fallback then refused it too. Invisible from either rule's own tests.
    """
    from covalentformer_eval.baselines.lm.parsing import parse_generation, TIER_MARKER
    # Miscased marker AND prose mentioning another molecule-shaped token.
    raw = ('Strategy: replace the c1ccccc1 ring with a pyridine.\n\n'
           'Product: "CCOc1ccncc1"')
    p = parse_generation(raw)
    assert p.status == "ok" and p.tier == TIER_MARKER, (
        "the marked product must be read from the marker, not competed for by prose tokens; "
        "this is the composed failure that silently discarded 20 valid products (p=%r, %r)"
        % (p.status, p.reason))
    assert p.smiles, "a product was named and must be returned"


# =============================================================================================
# Prompt evidence. The order requires the EXACT rendered prompt, not one reconstructed later.
#
# This is the same defect class as `no_match_kind`: the prompt is computed on the way in and
# could be dropped on the way out, and a field dropped on the way out is indistinguishable from
# a field that was never computed. So the declaration is asserted alongside the emitted row.
# =============================================================================================

def test_the_prompt_field_is_declared_in_RAW_FIELDS_and_barred_from_scored_rows():
    from covalentformer_eval.baselines import writers
    assert "prompt" in writers._RAW_FIELDS, (
        "the rendered prompt must be declared raw evidence; without the declaration it is "
        "silently dropped when the raw log is written, exactly as no_match_kind was")
    assert "prompt" not in writers._CONTRACT_FIELDS, (
        "a prompt on a scored row is a leakage surface; it belongs in the raw log only")


def test_the_recorded_prompt_is_byte_identical_to_what_the_renderer_produced():
    """Pins 'exact', not 'equivalent'. A re-rendered prompt is not evidence of what was sent."""
    from covalentformer_eval.baselines.lm.prompts import render_chatml
    from covalentformer_eval.baselines import writers

    msgs = [{"role": "system", "content": "You are a medicinal chemist."},
            {"role": "user", "content": "Starting molecule (SMILES): CCO"}]
    rendered = render_chatml(msgs)

    stream = writers.PredictionStream(method_id="m", checkpoint="ck", condition_id="c",
                                      seed=1, budget=1)
    stream.add({"query_id": "q_0", "method_id": "m", "checkpoint": "ck", "condition_id": "c",
                "seed": 1, "attempt_index": 0, "status": "ok",
                "product_smiles_raw": "CCN", "prompt": rendered})
    raw = stream._raw[-1]
    assert raw["prompt"] == rendered, "the raw log must carry the rendered bytes verbatim"
    # and the marker bytes in particular must survive, since they are what makes it the
    # model's own format rather than a paraphrase of it
    assert "<|im_start|>" in raw["prompt"] and "<|im_end|>" in raw["prompt"]


def test_an_absent_prompt_is_absent_not_empty_so_rules_are_distinguishable_from_a_drop():
    """A rule baseline has no prompt. That genuine absence must not look like a dropped field.

    `_RAW_FIELDS` is written only when the value is not None, so a rule row carries no `prompt`
    key at all -- which is how a reader tells 'this method has no prompt' from 'this method's
    prompt went missing'.
    """
    from covalentformer_eval.baselines import writers
    stream = writers.PredictionStream(method_id="r", checkpoint="v", condition_id="c",
                                      seed=1, budget=1)
    stream.add({"query_id": "q_0", "method_id": "r", "checkpoint": "v", "condition_id": "c",
                "seed": 1, "attempt_index": 0, "status": "ok", "product_smiles_raw": "CCN"})
    assert "prompt" not in stream._raw[-1]


def test_invalid_breakdown_attributes_truncation_to_us_not_the_method():
    """The split exists so an invalid rate can be interpreted; the attribution is its point.

    A generation cut off by max_new_tokens did not fail to do chemistry -- it was stopped.
    Counting it against the method charges the baseline for our decoding configuration, which is
    exactly how a formatting difference becomes a reported chemistry result.

    Planted per cause, because a breakdown that silently lumps two causes together reads as a
    confident attribution and is the thing this is meant to prevent.
    """
    from covalentformer_eval.baselines.lm.adapters import invalid_breakdown

    def row(**kw):
        base = dict(status="invalid", backend_error="", hit_token_limit=False,
                    n_candidates_seen=1, parse_reason="")
        base.update(kw)
        return base

    cases = {
        "backend_error": row(backend_error="CUDA OOM"),
        # Truncation takes precedence over the unparseable product it produced: a SMILES cut in
        # half is unparseable BECAUSE it was cut, and the remedy is the budget, not the model.
        "truncated_at_budget": row(hit_token_limit=True,
                                   parse_reason="marker_present_but_unusable:rdkit_unparseable"),
        "emitted_nothing": row(n_candidates_seen=0, parse_reason="no_parseable_candidate"),
        "unparseable_product": row(
            parse_reason="marker_present_but_unusable:rdkit_unparseable"),
        "policy_declined": row(parse_reason="disconnected"),
    }
    for cause, r in cases.items():
        b = invalid_breakdown([r])
        assert b["by_cause"] == {cause: 1}, (cause, b["by_cause"])

    ours = {"backend_error", "truncated_at_budget", "policy_declined"}
    b = invalid_breakdown(list(cases.values()))
    assert b["n_invalid"] == 5, b
    assert b["attributable_to_us"] == len(ours), b
    assert b["attributable_to_method"] == len(cases) - len(ours), b

    # `ok` rows are never counted: the denominator is the budget, not the failures.
    assert invalid_breakdown([dict(status="ok")])["n_invalid"] == 0


def test_identical_concentration_across_arms_is_not_a_confound():
    """The distinction a concentration index cannot make.

    Two arms truncating heavily on the SAME queries cannot have a budget difference carrying any
    gap between them; two arms truncating mildly on DIFFERENT queries can. A concentration
    summary reports the first as alarming and the second as benign, which is backwards.
    """
    from covalentformer_eval.baselines.budget_exposure import exposure_by_arm

    def att(qid, truncated):
        return {"query_id": qid, "hit_token_limit": truncated, "status": "invalid"}

    # Heavily concentrated, IDENTICAL: not a confound.
    same = exposure_by_arm({
        "m1": [att("q1", True)] * 25 + [att("q2", False)] * 25,
        "m2": [att("q1", True)] * 25 + [att("q2", False)] * 25,
    })
    assert same["pairwise"][0]["relation"] == "identical", same["pairwise"]
    assert same["n_any_arm_affected"] == 1, same

    # Mild, DIFFERENT queries: this is the confound.
    cross = exposure_by_arm({
        "m1": [att("q1", True), att("q2", False)],
        "m2": [att("q1", False), att("q2", True)],
    })
    assert cross["pairwise"][0]["relation"] == "disjoint", cross["pairwise"]
    assert cross["n_any_arm_affected"] == 2, cross

    # Nested: the exposure difference IS the set difference, a number not an adjective.
    nested = exposure_by_arm({
        "m1": [att("q1", True), att("q2", True)],
        "m2": [att("q1", True), att("q2", False)],
    })
    p = nested["pairwise"][0]
    assert p["relation"] == "nested", p
    assert p["only_in_m1"] == ["q2"] and p["only_in_m2"] == [], p

    # Partial overlap is NOT nested: no single exclusion makes the arms comparable.
    crossing = exposure_by_arm({
        "m1": [att("q1", True), att("q2", True), att("q3", False)],
        "m2": [att("q1", True), att("q2", False), att("q3", True)],
    })
    assert crossing["pairwise"][0]["relation"] == "crossing", crossing["pairwise"]


def test_the_excluded_hit_rate_never_ships_without_its_primary():
    """Both denominators, or the secondary is just a shrunk one."""
    from covalentformer_eval.baselines.budget_exposure import hits_excluding
    hits = {"q1": True, "q2": False, "q3": True, "q4": False}
    out = hits_excluding(hits, ["q2", "q4"])
    assert out["primary"] == {"hits": 2, "n": 4,
                              "what_it_answers": "is the method better"}
    sec = out["secondary_excluding_budget_affected"]
    assert sec["hits"] == 2 and sec["n"] == 2, sec
    assert sec["excluded_ids"] == ["q2", "q4"], sec
    # Hits among the EXCLUDED queries are reported, so dropping them cannot hide a success.
    assert sec["hits_among_excluded"] == 0, sec
    out2 = hits_excluding(hits, ["q1"])
    assert out2["secondary_excluding_budget_affected"]["hits_among_excluded"] == 1, out2
    # An id not in the set does not silently inflate the exclusion list.
    assert hits_excluding(hits, ["nope"])["secondary_excluding_budget_affected"][
        "excluded_ids"] == []


def test_the_pre_registered_policy_refuses_the_secondary_where_it_does_not_apply():
    """Pre-registration enforced by memory is not enforced.

    Three of the four relations do not license the excluded-subset secondary, and the risk is
    computing it anyway and deciding afterwards -- which is choosing the exclusion that makes the
    comparison legible after seeing which arm it favours. So the figure is made UNAVAILABLE for
    those relations rather than discouraged.
    """
    import pytest
    from covalentformer_eval.baselines.budget_exposure import (RELATION_POLICY,
                                                               report_for_relation)
    exposure = {"affected_by_arm": {"m1": ["q1"], "m2": ["q2"]},
                "any_arm_affected": ["q1", "q2"]}
    hits = {"q1": True, "q2": False, "q3": True}

    for rel in ("identical", "crossing", "disjoint"):
        out = report_for_relation(rel, exposure, hits)
        assert out["secondary_shipped"] is False, rel
        assert "hits" not in out, "the secondary was computed for %s anyway" % rel
        assert out["secondary_withheld_because"], rel

    nested = report_for_relation("nested", exposure, hits)
    assert nested["secondary_shipped"] is True
    assert nested["hits"]["primary"]["n"] == 3, nested["hits"]
    assert nested["hits"]["secondary_excluding_budget_affected"]["n"] == 1, nested["hits"]

    # `nested` without the hits cannot silently ship an empty secondary.
    with pytest.raises(ValueError):
        report_for_relation("nested", exposure, None)
    # An unrecognised relation is not quietly treated as the safe case.
    with pytest.raises(ValueError):
        report_for_relation("mostly_identical", exposure, hits)

    assert set(RELATION_POLICY) == {"identical", "nested", "crossing", "disjoint"}
    assert sum(p["ship_secondary"] for p in RELATION_POLICY.values()) == 1, \
        "exactly one relation licenses the secondary"
