"""The PROBE episode loop, exercised against a STUB backend.

WHAT A GREEN RUN HERE DOES AND DOES NOT SHOW. Every test in this file drives a scripted stub
that honours the chat interface. A green run means the LOOP is correct: budgets are enforced,
every scheduled attempt is emitted, a tool is called and its result reaches the next turn, and a
misbehaving backend becomes an accounted failure rather than a lost attempt.

It shows NOTHING about PROBE's chemistry, and nothing about whether the loop survives a real
model's output. PROBE has never been run against real weights -- it needs a served 8B model and
both A100s are committed -- and `verified_against` stays empty until it has. There is a test
below that asserts exactly that, so a green suite cannot be mistaken for a working agent.
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from covalentformer_eval.adapters import sequence_based as sq
from covalentformer_eval.baselines import probe_backend as pb
from covalentformer_eval.generation.interface import GenerationQuery, Mode

PARENT = "Cc1ccc(C(=O)Nc2ccccc2)cc1"
PRODUCT = "N#Cc1ccc(C(=O)Nc2ccccc2)cc1"
BAD = "C1CC1(((("


def _query(mode=Mode.A, qid="q1", goal=None):
    return GenerationQuery(query_id=qid, mode=mode, parent_smiles=PARENT,
                           goal_text=goal, goal_class="potency" if goal else None)


def _answer(smi=PRODUCT):
    return pb.ChatResponse(text=f"PRODUCT: {smi}")


def _tool(name="validate_smiles", args=None):
    return pb.ChatResponse(text="", tool_calls=[pb.ToolCall(name=name,
                                                            arguments=args or {"smiles": PRODUCT})])


def _adapter(backend, **kw):
    kw.setdefault("episode_call_budget", 4)
    return sq.ProbeAdapter(endpoint="stub://local", served_model="stub-model",
                           backend=backend, **kw)


# =============================================================================================
# The stub must itself be a faithful stand-in, or every test below proves nothing
# =============================================================================================

class TestTheStubBackend:

    def test_it_satisfies_the_same_interface_the_real_backend_does(self):
        """Checked on INSTANCES: the loop holds an instance, not a class."""
        stub = pb.StubChatBackend([], served_model="m")
        real = pb.OpenAICompatBackend(endpoint="http://x", served_model="m")
        import inspect
        for attr in ("served_model", "checkpoint_id", "is_stand_in", "chat"):
            assert hasattr(stub, attr) and hasattr(real, attr), attr
        # Same call signature, or "swap the backend" is not a swap.
        assert (inspect.signature(stub.chat).parameters.keys()
                == inspect.signature(real.chat).parameters.keys())

    def test_it_records_every_call_it_received(self):
        b = pb.StubChatBackend([_answer(), _answer()], served_model="m")
        b.chat([{"role": "user", "content": "hi"}], max_tokens=10, temperature=0.0, seed=1)
        assert len(b.calls) == 1
        assert b.calls[0]["messages"][0]["content"] == "hi"

    def test_it_runs_out_rather_than_repeating_its_last_answer(self):
        """A stub that silently repeats would hide a loop that calls more often than it should."""
        b = pb.StubChatBackend([_answer()], served_model="m")
        b.chat([], max_tokens=1, temperature=0.0, seed=1)
        with pytest.raises(pb.StubExhausted):
            b.chat([], max_tokens=1, temperature=0.0, seed=1)


# =============================================================================================
# Attempt accounting: an episode is an attempt
# =============================================================================================

class TestEpisodeAccounting:

    def test_k_episodes_produce_exactly_k_attempts(self):
        b = pb.StubChatBackend([_answer()] * 3, served_model="m")
        out = _adapter(b).run(_query(), k=3, seed=1)
        assert len(out) == 3
        assert [a.attempt_index for a in out] == [0, 1, 2]
        assert all(a.status == "ok" for a in out)

    def test_a_tool_call_does_not_consume_an_attempt(self):
        """One attempt is an EPISODE. A tool turn inside it is not a second attempt."""
        b = pb.StubChatBackend([_tool(), _answer()], served_model="m")
        out = _adapter(b).run(_query(), k=1, seed=1)
        assert len(out) == 1
        assert out[0].status == "ok"
        assert out[0].n_model_calls == 2
        assert out[0].n_tool_calls == 1

    def test_the_call_budget_is_enforced_and_the_attempt_is_still_emitted(self):
        """An agent that never answers must not spend unlimited calls, nor vanish."""
        b = pb.StubChatBackend([_tool()] * 50, served_model="m")
        out = _adapter(b, episode_call_budget=3).run(_query(), k=1, seed=1)
        assert len(out) == 1
        assert out[0].status == "empty"
        assert out[0].n_model_calls == 3, "the budget is a hard ceiling on model calls"
        assert "budget" in out[0].parse_reason.lower()
        assert len(b.calls) == 3, "the loop must not call past the budget"

    def test_the_tool_budget_is_separate_from_the_call_budget(self):
        b = pb.StubChatBackend([_tool()] * 50, served_model="m")
        out = _adapter(b, episode_call_budget=10, tool_call_budget=2).run(_query(), k=1, seed=1)
        assert out[0].n_tool_calls == 2
        assert "tool" in out[0].parse_reason.lower()

    def test_a_backend_error_becomes_k_accounted_attempts_not_a_lost_budget(self):
        b = pb.StubChatBackend([], served_model="m", raise_exc=RuntimeError("endpoint down"))
        out = _adapter(b).run(_query(), k=4, seed=1)
        assert len(out) == 4
        assert all(a.status == "error" for a in out)
        assert all("endpoint down" in (a.parse_reason or "") for a in out)

    def test_an_unparseable_answer_is_invalid_and_still_consumes_its_episode(self):
        """A one-call episode has no turn left to recover in, so the bad answer stands."""
        b = pb.StubChatBackend([_answer(BAD)], served_model="m")
        out = _adapter(b, episode_call_budget=1).run(_query(), k=1, seed=1)
        assert out[0].status == "invalid", out[0].parse_reason
        assert out[0].product_smiles_raw is None
        assert out[0].n_model_calls == 1

    def test_a_bad_answer_is_retried_INSIDE_the_episode_when_budget_remains(self):
        """The point of an episode: an unusable reply costs a turn, not the attempt."""
        b = pb.StubChatBackend([_answer(BAD), _answer()], served_model="m")
        out = _adapter(b, episode_call_budget=4).run(_query(), k=1, seed=1)
        assert out[0].status == "ok"
        assert out[0].n_model_calls == 2
        # The model must be TOLD its answer was unusable, or the retry is blind resampling.
        assert any("not usable" in m.get("content", "")
                   for m in b.calls[1]["messages"] if m.get("role") == "user")

    def test_each_episode_gets_its_own_seed_stream(self):
        b = pb.StubChatBackend([_answer()] * 4, served_model="m")
        _adapter(b).run(_query(), k=4, seed=11)
        seeds = [c["seed"] for c in b.calls]
        assert len(set(seeds)) == 4, "episodes sharing a seed are not independent draws"


# =============================================================================================
# The tool channel
# =============================================================================================

class TestTools:

    def test_the_tool_result_reaches_the_next_turn(self):
        b = pb.StubChatBackend([_tool(), _answer()], served_model="m")
        _adapter(b).run(_query(), k=1, seed=1)
        second = b.calls[1]["messages"]
        assert any(m.get("role") == "tool" for m in second), \
            "the model must see what its tool returned, or the tool channel is decorative"

    def test_an_unknown_tool_is_reported_to_the_model_not_crashed_on(self):
        b = pb.StubChatBackend([_tool(name="dial_a_chemist"), _answer()], served_model="m")
        out = _adapter(b).run(_query(), k=1, seed=1)
        assert out[0].status == "ok"
        msg = [m for m in b.calls[1]["messages"] if m.get("role") == "tool"][-1]
        assert "unknown tool" in msg["content"].lower()

    def test_validate_smiles_reports_truthfully_both_ways(self):
        assert "valid" in pb.TOOLS["validate_smiles"]({"smiles": PRODUCT}).lower()
        assert "not" in pb.TOOLS["validate_smiles"]({"smiles": BAD}).lower()

    def test_no_tool_can_read_the_reference_answer(self):
        """A tool that could look up the literature product would score the corpus, not PROBE."""
        for name, fn in pb.TOOLS.items():
            src = fn.__doc__ or ""
            assert "reference" not in src.lower() or "never" in src.lower(), name
        assert "lookup_product" not in pb.TOOLS
        assert "search_literature" not in pb.TOOLS


# =============================================================================================
# Configuration, not a rewrite
# =============================================================================================

class TestBackendIsConfiguration:

    def test_without_a_backend_or_endpoint_probe_refuses(self):
        a = sq.ProbeAdapter()
        assert a.applicability(_query()).ok is False
        with pytest.raises(NotImplementedError):
            a.run(_query(), k=1, seed=1)

    def test_with_a_stub_backend_it_is_applicable(self):
        b = pb.StubChatBackend([_answer()], served_model="m")
        assert _adapter(b).applicability(_query()).ok is True

    def test_the_real_backend_is_selected_by_configuration_alone(self):
        """Swapping stub for real must not need a different code path."""
        real = pb.OpenAICompatBackend(endpoint="http://127.0.0.1:8000", served_model="qwen3-8b")
        a = sq.ProbeAdapter(endpoint="http://127.0.0.1:8000", served_model="qwen3-8b",
                            backend=real)
        assert a.applicability(_query()).ok is True
        assert a.backend is real

    def test_the_stub_is_marked_as_a_stand_in_and_the_real_one_is_not(self):
        assert pb.StubChatBackend([], served_model="m").is_stand_in is True
        assert pb.OpenAICompatBackend(endpoint="http://x", served_model="m").is_stand_in is False

    def test_a_stub_run_is_stamped_so_it_cannot_pass_as_a_result(self):
        b = pb.StubChatBackend([_answer()], served_model="m")
        out = _adapter(b).run(_query(), k=1, seed=1)
        assert "STUB" in out[0].checkpoint.upper()


# =============================================================================================
# The claim guard
# =============================================================================================

def test_probe_still_claims_no_verification_against_real_weights():
    """A green file of stub tests is not evidence that PROBE works."""
    a = sq.ProbeAdapter()
    assert a.verified_against == ()
    assert a.blocker


def test_the_disclosure_travels_and_names_the_budget():
    b = pb.StubChatBackend([_answer()], served_model="m")
    out = _adapter(b, episode_call_budget=6).run(_query(), k=1, seed=1)
    assert "6" in out[0].policy_disclosure
    assert "episode" in out[0].policy_disclosure.lower()


def test_the_scored_id_still_carries_the_budget():
    assert sq.ProbeAdapter(episode_call_budget=5).id == "probe+calls5"
    assert sq.ProbeAdapter(episode_call_budget=9).id != sq.ProbeAdapter(episode_call_budget=5).id
