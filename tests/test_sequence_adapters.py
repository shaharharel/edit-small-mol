"""CPU tests for the Mol2Mol, incremental-CLM and PROBE adapters.

WHAT THESE TESTS DO AND DO NOT SHOW. Every test here runs on CPU against fixtures or a stubbed
sampler and loads no checkpoint, so a green run means the INTERFACE holds.

That is a weaker claim than it is for the other adapters in one specific way, and the difference
is worth stating: Mol2Mol HAS been run against its real prior on CPU and has produced molecules
(see `test_mol2mol_real_prior_*`, which SKIP unless REINVENT4_ROOT points at a checkout holding
the prior). Those two tests are the only tests in this repository that exercise a real
checkpoint. They are skipped rather than removed when the prior is absent, so the suite stays
runnable in a clean checkout without quietly dropping the only real-inference coverage there is.
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from covalentformer_eval.adapters import sequence_based as sq
from covalentformer_eval.generation.interface import GenerationQuery, Mode

PARENT = "Cc1ccc(C(=O)Nc2ccccc2)cc1"
BAD_SMILES = "C1CC1(((("


def _query(mode=Mode.A, smiles=PARENT, qid="q1", goal=None):
    return GenerationQuery(query_id=qid, mode=mode, parent_smiles=smiles,
                           goal_text=goal, goal_class="potency" if goal else None)


def _prior_available() -> bool:
    p = sq.mol2mol_prior_path()
    return bool(p and os.path.exists(p))


needs_prior = pytest.mark.skipif(
    not _prior_available(),
    reason="real mol2mol prior absent; set REINVENT4_ROOT to a REINVENT4 checkout")


# =============================================================================================
# Goal blindness -- the disclosure this module exists to carry
# =============================================================================================

class TestGoalBlindnessDisclosure:

    @pytest.mark.parametrize("cls", [sq.Mol2MolAdapter, sq.IncrementalCLMAdapter])
    def test_mode_a_id_is_bare(self, cls):
        """In mode A the method is asked the question it can answer: no qualifier."""
        a = cls()
        assert a.scored_id(Mode.A) == a.base_id
        assert a.stream_disclosure(Mode.A) == ""

    @pytest.mark.parametrize("cls", [sq.Mol2MolAdapter, sq.IncrementalCLMAdapter])
    @pytest.mark.parametrize("mode", [Mode.B, Mode.C])
    def test_goal_modes_carry_the_qualifier_in_the_id(self, cls, mode):
        a = cls()
        assert a.scored_id(mode) == f"{a.base_id}+{sq.GOAL_BLIND_POLICY_ID}"
        assert "cannot read the design goal" in a.stream_disclosure(mode)

    def test_the_bare_name_does_not_match_the_goal_mode_id(self):
        """The property that matters downstream: a consumer keying on 'mol2mol' misses mode B."""
        a = sq.Mol2MolAdapter()
        assert a.scored_id(Mode.B) != "mol2mol"
        assert a.scored_id(Mode.B).startswith("mol2mol+")

    def test_the_id_is_composed_not_typed(self):
        """Change the policy id and the scored id must change with it."""
        a = sq.Mol2MolAdapter()
        before = a.scored_id(Mode.B)
        original = sq.GOAL_BLIND_POLICY_ID
        try:
            sq.GOAL_BLIND_POLICY_ID = "some_other_policy"
            assert a.scored_id(Mode.B) == "mol2mol+some_other_policy"
            assert a.scored_id(Mode.B) != before
        finally:
            sq.GOAL_BLIND_POLICY_ID = original

    def test_probe_is_not_goal_blind(self):
        """PROBE drives a chat model and CAN read a goal; it must not claim the disclosure."""
        p = sq.ProbeAdapter()
        assert p.goal_blind is False
        assert "cannot read the design goal" not in p.stream_disclosure(Mode.B)


# =============================================================================================
# Mol2Mol: input construction, applicability, accounting -- all stubbed
# =============================================================================================

class _StubBatch:
    def __init__(self, outputs):
        self.output = list(outputs)


class _StubSampler:
    """Stands in for Mol2MolSampler. Records how it was constructed."""

    last_kwargs = None

    def __init__(self, **kw):
        type(self).last_kwargs = dict(kw)
        self._outputs = kw.pop("_outputs", None)

    def sample(self, smilies):
        return _StubBatch(type(self)._queued)


def _stub_mol2mol(monkeypatch, outputs, *, raise_exc=None):
    """Patch the sampler and the model load so no checkpoint is touched.

    THE TOP-LEVEL ``reinvent`` STAND-IN IS LOAD-BEARING. ``Mol2MolAdapter.applicability``
    imports the top-level ``reinvent`` package, not the deep sampler module this helper
    fakes. Without the stand-in, every test built on this helper runs the NOT-APPLICABLE
    branch of ``run()`` -- k refused attempts, sampler never constructed -- on any machine
    that lacks a REINVENT4 checkout, while passing on one that has it. That is how six
    accounting tests stayed green on a developer machine and red in a clean checkout.

    The stand-in is confined to this helper, which only stubbed tests call.
    ``TestMol2MolAgainstTheRealPrior`` does not call it and still requires the real package.
    ``TestTheReinventDependencyIsRequired`` is the negative control: it blocks the real
    package first, so deleting the ``setitem`` below goes red on EVERY machine.
    """
    import covalentformer_eval.adapters.sequence_based as mod

    class S(_StubSampler):
        _queued = outputs

        def sample(self, smilies):
            if raise_exc is not None:
                raise raise_exc
            return _StubBatch(outputs)

    import types
    monkeypatch.setitem(sys.modules, "reinvent", types.ModuleType("reinvent"))
    fake_mod = types.ModuleType("reinvent.runmodes.samplers.mol2mol")
    fake_mod.Mol2MolSampler = S
    monkeypatch.setitem(sys.modules, "reinvent.runmodes.samplers.mol2mol", fake_mod)
    monkeypatch.setattr(mod.Mol2MolAdapter, "load", lambda self: object())
    return S


# =============================================================================================
# Negative control for the stand-in above. These tests behave IDENTICALLY whether or not a
# REINVENT4 checkout is importable, so the dependency-absent code path is exercised on every
# machine and cannot silently re-green on one that happens to have REINVENT4 installed.
#
# `sys.modules[name] = None` is the import system's own "this module is absent" sentinel:
# `import reinvent` then raises ImportError regardless of what is on disk.
# =============================================================================================

def _block_reinvent(monkeypatch):
    """Make the top-level ``reinvent`` package unimportable for this test only."""
    monkeypatch.setitem(sys.modules, "reinvent", None)


class TestTheReinventDependencyIsRequired:

    def test_the_block_helper_actually_blocks(self, monkeypatch):
        """Negative control on the control: prove `import reinvent` really fails."""
        _block_reinvent(monkeypatch)
        with pytest.raises(ImportError):
            import reinvent  # noqa: F401

    def test_an_absent_reinvent_package_is_reported_as_missing(self, monkeypatch):
        _block_reinvent(monkeypatch)
        app = sq.Mol2MolAdapter(prior_path=__file__).applicability(_query())
        assert app.ok is False
        assert any("reinvent" in m for m in app.missing), app.missing

    def test_an_absent_reinvent_package_refuses_the_whole_budget(self, monkeypatch):
        """The dependency-absent branch must still account for every scheduled attempt."""
        _block_reinvent(monkeypatch)
        out = sq.Mol2MolAdapter(prior_path=__file__).run(_query(), k=3, seed=1)
        assert len(out) == 3
        assert all(x.status == "refused" for x in out), [x.status for x in out]
        assert all("reinvent" in (x.parse_reason or "") for x in out)

    def test_the_stub_helper_makes_the_sampler_reachable_without_a_checkout(self, monkeypatch):
        """THE REGRESSION GUARD.

        Blocks the real package, THEN applies the stub helper, so the helper's own
        ``reinvent`` stand-in is the only thing that can make ``run()`` reach the sampler.
        Remove that one line and this test fails on a machine with REINVENT4 installed too.
        """
        _block_reinvent(monkeypatch)
        S = _stub_mol2mol(monkeypatch, ["CCO", "CCN"])
        out = sq.Mol2MolAdapter(prior_path=__file__).run(_query(), k=2, seed=1)
        assert [x.status for x in out] == ["ok", "ok"], \
            [(x.status, x.parse_reason) for x in out]
        assert S.last_kwargs is not None, "the stubbed sampler was never constructed"

    def test_the_real_prior_tests_do_not_use_the_stand_in(self):
        """The mock must not leak into the only real-checkpoint coverage there is."""
        import inspect
        src = inspect.getsource(TestMol2MolAgainstTheRealPrior)
        assert "_stub_mol2mol" not in src, \
            "a real-checkpoint test calling the stub helper is not a dependency check"
        assert "sys.modules" not in src


class TestMol2MolInputs:

    def test_only_the_parent_smiles_reaches_the_model(self):
        a = sq.Mol2MolAdapter()
        b = a.build_inputs(_query(Mode.B, goal="improve metabolic stability"))
        assert b["smiles"] == [PARENT]
        assert b["parent_smiles"] == PARENT

    def test_a_supplied_goal_is_recorded_as_discarded_not_silently_dropped(self):
        a = sq.Mol2MolAdapter()
        b = a.build_inputs(_query(Mode.B, goal="improve metabolic stability"))
        assert "goal_text" in b["discarded_inputs"], \
            "a goal was supplied and ignored without being recorded"
        assert b["policy_disclosure"], "mode B must carry the goal-blind disclosure"

    def test_mode_a_discards_nothing(self):
        a = sq.Mol2MolAdapter()
        b = a.build_inputs(_query(Mode.A))
        assert b["discarded_inputs"] == []
        assert b["policy_disclosure"] == ""

    def test_no_anchor_policy_is_imposed(self):
        """Unlike Delete/Diffleop, the harness supplies no part of the answer."""
        a = sq.Mol2MolAdapter()
        b = a.build_inputs(_query(Mode.A))
        assert "anchor" not in str(b).lower()
        assert a.scored_id(Mode.A) == "mol2mol"


class TestMol2MolApplicability:

    def test_unparseable_parent_is_not_applicable(self):
        a = sq.Mol2MolAdapter(prior_path=__file__)       # a file that exists, so only SMILES fails
        app = a.applicability(_query(smiles=BAD_SMILES))
        assert not app.ok
        assert any("parent_smiles" in m for m in app.missing)

    def test_missing_prior_is_a_missing_asset_not_a_crash(self, monkeypatch):
        monkeypatch.delenv("REINVENT4_ROOT", raising=False)
        a = sq.Mol2MolAdapter()
        app = a.applicability(_query())
        assert not app.ok
        assert any("REINVENT4_ROOT" in m for m in app.missing)

    def test_mode_c_records_that_pocket_context_is_discarded(self):
        a = sq.Mol2MolAdapter(prior_path=__file__)
        app = a.applicability(_query(Mode.C, goal="improve selectivity"))
        assert any("pocket" in n for n in app.notes)

    def test_requires_no_gpu(self):
        assert sq.Mol2MolAdapter().requires_gpu is False


class TestMol2MolAttemptAccounting:

    def test_k_draws_produce_exactly_k_attempts(self, monkeypatch):
        _stub_mol2mol(monkeypatch, ["CCO", "CCCO", "CCN", "c1ccccc1"])
        a = sq.Mol2MolAdapter(prior_path=__file__)
        out = a.run(_query(), k=4, seed=1)
        assert len(out) == 4
        assert [x.attempt_index for x in out] == [0, 1, 2, 3]
        assert all(x.status == "ok" for x in out)

    def test_a_short_sampler_return_becomes_empty_attempts_not_a_short_stream(self, monkeypatch):
        """The budget stays the budget: 2 sequences against a budget of 5 is 5 rows."""
        _stub_mol2mol(monkeypatch, ["CCO", "CCCO"])
        a = sq.Mol2MolAdapter(prior_path=__file__)
        out = a.run(_query(), k=5, seed=1)
        assert len(out) == 5
        assert [x.status for x in out] == ["ok", "ok", "empty", "empty", "empty"]
        assert all("counted as empty rather than dropped" in x.note for x in out[2:])

    def test_an_unparseable_generation_is_invalid_and_still_consumes_its_attempt(self, monkeypatch):
        _stub_mol2mol(monkeypatch, ["CCO", BAD_SMILES, "CCN"])
        a = sq.Mol2MolAdapter(prior_path=__file__)
        out = a.run(_query(), k=3, seed=1)
        assert [x.status for x in out] == ["ok", "invalid", "ok"]
        assert out[1].product_smiles_raw is None, \
            "an invalid attempt must not carry a structure onto a scored row"
        assert len(out) == 3

    def test_a_sampler_exception_becomes_k_error_attempts_not_a_lost_budget(self, monkeypatch):
        _stub_mol2mol(monkeypatch, [], raise_exc=RuntimeError("cuda is on fire"))
        a = sq.Mol2MolAdapter(prior_path=__file__)
        out = a.run(_query(), k=6, seed=1)
        assert len(out) == 6
        assert all(x.status == "error" for x in out)
        assert all("cuda is on fire" in x.parse_reason for x in out)

    def test_an_inapplicable_query_is_refused_across_the_whole_budget(self, monkeypatch):
        monkeypatch.delenv("REINVENT4_ROOT", raising=False)
        a = sq.Mol2MolAdapter()
        out = a.run(_query(), k=4, seed=1)
        assert len(out) == 4
        assert all(x.status == "refused" for x in out)
        assert all("not applicable" in x.parse_reason for x in out)

    def test_a_parent_copy_is_flagged_and_kept(self, monkeypatch):
        """Returning the input unchanged is a result, not something to filter out."""
        _stub_mol2mol(monkeypatch, [PARENT, "CCO"])
        a = sq.Mol2MolAdapter(prior_path=__file__)
        out = a.run(_query(), k=2, seed=1)
        assert out[0].is_parent_copy is True
        assert out[0].status == "ok", "a parent copy is a valid molecule the model chose to emit"
        assert out[1].is_parent_copy is False

    def test_deduplication_is_off_so_the_denominator_is_not_shrunk(self, monkeypatch):
        S = _stub_mol2mol(monkeypatch, ["CCO", "CCO", "CCO"])
        a = sq.Mol2MolAdapter(prior_path=__file__)
        out = a.run(_query(), k=3, seed=1)
        assert len(out) == 3
        assert S.last_kwargs["unique_sequences"] is False
        assert sq.attempt_summary(out)["n_duplicate_draws"] == 2

    def test_budget_of_zero_is_refused(self):
        a = sq.Mol2MolAdapter(prior_path=__file__)
        with pytest.raises(sq.AttemptAccountingError):
            a.run(_query(), k=0, seed=1)

    def test_accounting_catches_a_skipped_attempt(self):
        good = [sq.SequenceAttempt(query_id="q", method_id="m", checkpoint="c",
                                   condition_id="control", seed=1, attempt_index=i, status="ok")
                for i in range(4)]
        sq.assert_attempt_accounting(good, 4)
        with pytest.raises(sq.AttemptAccountingError):
            sq.assert_attempt_accounting(good[:3], 4)

    def test_accounting_catches_a_status_outside_the_contract(self):
        bad = [sq.SequenceAttempt(query_id="q", method_id="m", checkpoint="c",
                                  condition_id="control", seed=1, attempt_index=0,
                                  status="almost_ok")]
        with pytest.raises(sq.AttemptAccountingError):
            sq.assert_attempt_accounting(bad, 1)


class TestMol2MolWriterIntegration:

    def test_attempts_pass_the_prediction_contract(self, monkeypatch, tmp_path):
        from covalentformer_eval.baselines import writers as W
        _stub_mol2mol(monkeypatch, ["CCO", "CCCO", BAD_SMILES])
        a = sq.Mol2MolAdapter(prior_path=__file__)
        out = a.run(_query(), k=3, seed=7)

        s = W.PredictionStream(method_id=a.scored_id(Mode.A), checkpoint=a.checkpoint_id,
                               condition_id="control", seed=7, budget=3,
                               policy_disclosure=a.stream_disclosure(Mode.A))
        for x in out:
            s.add(x)
        res = W.write_streams([s], str(tmp_path / "p.jsonl"), str(tmp_path / "raw.jsonl"))
        assert res["n_rows"] == 3
        assert res["streams"][0]["emitted"] == 3
        assert res["streams"][0]["scheduled"] == 3
        assert res["any_stand_in"] is False, "the real prior must not be stamped as a stand-in"

    def test_a_goal_mode_stream_must_declare_the_disclosure(self, monkeypatch, tmp_path):
        """The writer refuses an attempt whose disclosure the stream does not declare."""
        from covalentformer_eval.baselines import writers as W
        _stub_mol2mol(monkeypatch, ["CCO"])
        a = sq.Mol2MolAdapter(prior_path=__file__)
        out = a.run(_query(Mode.B, goal="improve potency"), k=1, seed=7)

        undeclared = W.PredictionStream(method_id=a.scored_id(Mode.B), checkpoint=a.checkpoint_id,
                                        condition_id="control", seed=7, budget=1)
        with pytest.raises(W.StreamError):
            undeclared.add(out[0])

        declared = W.PredictionStream(method_id=a.scored_id(Mode.B), checkpoint=a.checkpoint_id,
                                      condition_id="control", seed=7, budget=1,
                                      policy_disclosure=a.stream_disclosure(Mode.B))
        declared.add(out[0])        # must not raise

    def test_raw_diagnostics_do_not_reach_a_scored_row(self, monkeypatch, tmp_path):
        import json
        from covalentformer_eval.baselines import writers as W
        _stub_mol2mol(monkeypatch, ["CCO"])
        a = sq.Mol2MolAdapter(prior_path=__file__)
        out = a.run(_query(), k=1, seed=7)
        s = W.PredictionStream(method_id="mol2mol", checkpoint=a.checkpoint_id,
                               condition_id="control", seed=7, budget=1)
        s.add(out[0])
        W.write_streams([s], str(tmp_path / "p.jsonl"), str(tmp_path / "raw.jsonl"))
        row = json.loads((tmp_path / "p.jsonl").read_text().splitlines()[0])
        for forbidden in ("raw_text", "note", "is_parent_copy", "policy_disclosure",
                          "parse_reason"):
            assert forbidden not in row, f"{forbidden} leaked onto a scored prediction row"


# =============================================================================================
# incremental-CLM: the blocker is the point
# =============================================================================================

class TestIncrementalCLM:

    def test_without_a_prior_it_is_not_applicable(self):
        a = sq.IncrementalCLMAdapter()
        app = a.applicability(_query())
        assert not app.ok
        assert any("general pretrained prior" in m for m in app.missing)

    def test_a_demo_workspace_h5_is_REFUSED_as_a_prior(self, tmp_path):
        """The exact mistake REGISTRY.md made: a file is present, so it looks ready.

        The 11 .h5 files upstream are PPARG demo runs under example_workspace/. An applicability
        check that only asked 'does a file exist' would accept one and score a PPARG-focused
        model against a covalent-programme parent.
        """
        demo = tmp_path / "example_workspace" / "runs" / "prospective1" / "models"
        demo.mkdir(parents=True)
        h5 = demo / "pparg_2l_rnd.h5"
        h5.write_bytes(b"not really an h5")
        a = sq.IncrementalCLMAdapter(prior_h5=str(h5))
        app = a.applicability(_query())
        assert not app.ok
        assert any("example_workspace" in m for m in app.missing)
        assert any("PPARG" in n for n in app.notes)

    def test_a_prior_outside_the_demo_workspace_is_accepted(self, tmp_path):
        p = tmp_path / "general_prior.h5"
        p.write_bytes(b"x")
        a = sq.IncrementalCLMAdapter(prior_h5=str(p))
        assert a.applicability(_query()).ok

    def test_run_refuses_rather_than_returning_nothing(self):
        a = sq.IncrementalCLMAdapter()
        with pytest.raises(NotImplementedError) as e:
            a.run(_query(), k=4, seed=1)
        assert "never executed" in str(e.value)

    def test_the_blocker_is_recorded_and_classed(self):
        """UPDATED 2026-12-24: the blocker is now two blockers and the class says so.

        The missing prior was the known half. The half established on 2026-12-24 is that the
        method is programme-specific BY CONSTRUCTION -- it generates only after an incremental
        fine-tune on a potency-ordered SAR series -- so obtaining a general prior would not make
        it runnable over single-parent queries. A class naming only the asset would have left
        that reading as "blocked on a download".
        """
        a = sq.IncrementalCLMAdapter()
        assert "PPARG" in a.blocker
        assert "series" in a.blocker, (
            "the design mismatch is the blocker that a prior would not solve; it must be recorded")
        assert a.blocker_class == "external (asset/licence/approval) + method-design mismatch"

    def test_the_repository_url_resolves_to_the_clone_we_pinned(self):
        """A revision is only retrievable through a url that resolves.

        The recorded url was `ETHmodlab/incremental-clm`, which 404s; the clone's own origin and
        its README both say `AkMerk/incremental-clm`. A full 40-character sha against a
        non-existent repository is decorative.
        """
        assert sq.INCREMENTAL_CLM_REPO.url == "https://github.com/AkMerk/incremental-clm"
        assert sq.INCREMENTAL_CLM_REPO.licence == "MIT"
        assert sq.IncrementalCLMAdapter().checkpoint_id.startswith("AkMerk/incremental-clm@")

    def test_inputs_are_built_without_a_prior(self):
        """Input construction must not depend on the asset that is missing."""
        a = sq.IncrementalCLMAdapter()
        b = a.build_inputs(_query(Mode.B, goal="improve selectivity"))
        assert b["seed_smiles"] == PARENT
        assert "goal_text" in b["discarded_inputs"]


# =============================================================================================
# PROBE: the agent-episode accounting problem
# =============================================================================================

class TestProbe:

    def test_without_an_endpoint_it_is_not_applicable(self):
        p = sq.ProbeAdapter()
        app = p.applicability(_query())
        assert not app.ok
        assert any("endpoint" in m for m in app.missing)

    def test_with_an_endpoint_and_model_it_is_applicable(self):
        p = sq.ProbeAdapter(endpoint="http://localhost:8000/v1", served_model="qwen3-8b")
        assert p.applicability(_query()).ok

    def test_the_episode_call_budget_is_part_of_the_scored_id(self):
        """Two PROBE configurations with different internal budgets are different methods."""
        a = sq.ProbeAdapter(episode_call_budget=8)
        b = sq.ProbeAdapter(episode_call_budget=32)
        assert a.scored_id(Mode.A) != b.scored_id(Mode.A)
        assert a.scored_id(Mode.A) == "probe+calls8"
        assert b.scored_id(Mode.A) == "probe+calls32"

    def test_the_bare_name_does_not_match_the_scored_id(self):
        assert sq.ProbeAdapter().scored_id(Mode.A) != "probe"

    def test_every_mode_discloses_that_an_attempt_is_an_episode(self):
        p = sq.ProbeAdapter(episode_call_budget=8)
        for mode in (Mode.A, Mode.B, Mode.C):
            d = p.stream_disclosure(mode)
            assert "AGENT EPISODE" in d
            assert "8" in d
            assert "not comparable attempt-for-attempt" in d

    def test_the_disclosure_is_surfaced_in_applicability_even_when_applicable(self):
        p = sq.ProbeAdapter(endpoint="http://localhost:8000/v1", served_model="qwen3-8b")
        app = p.applicability(_query())
        assert app.ok
        assert any("AGENT EPISODE" in n for n in app.notes), \
            "an applicable PROBE query must still carry the episode disclosure"

    def test_probe_crosses_the_same_leakage_boundary(self):
        """PROBE can read a goal, so it gets the full payload -- and nothing more than it."""
        p = sq.ProbeAdapter(endpoint="e", served_model="m")
        b = p.build_inputs(_query(Mode.B, goal="improve potency"))
        assert b["payload"]["goal_text"] == "improve potency"
        assert "product_smiles" not in b["payload"]
        assert "product_key" not in b["payload"]

    def test_run_refuses_rather_than_returning_nothing(self):
        p = sq.ProbeAdapter()
        with pytest.raises(NotImplementedError) as e:
            p.run(_query(), k=4, seed=1)
        assert "gave up" in str(e.value)

    def test_the_blocker_is_recorded_and_classed(self):
        p = sq.ProbeAdapter()
        assert "served" in p.blocker
        assert p.blocker_class == "A100-only"


# =============================================================================================
# Registry
# =============================================================================================

class TestRegistry:

    def test_the_three_previously_unimplemented_methods_resolve(self):
        assert sorted(sq.REGISTRY) == ["incremental_clm", "mol2mol", "probe"]
        for mid in sq.REGISTRY:
            assert sq.get(mid).base_id == mid

    def test_an_unknown_method_raises_rather_than_returning_a_default(self):
        with pytest.raises(KeyError):
            sq.get("not_a_method")


# =============================================================================================
# THE REAL CHECKPOINT. Skipped when the prior is absent, never removed.
# =============================================================================================

class TestMol2MolAgainstTheRealPrior:
    """The only tests in this repository that load a real baseline checkpoint."""

    @needs_prior
    def test_the_prior_on_disk_matches_its_pinned_size_and_sha256(self):
        v = sq.Mol2MolAdapter().verify_prior()
        assert v["present"] is True
        assert v["size_bytes"] == sq.MOL2MOL_PRIOR_BYTES
        assert v["sha256"] == sq.MOL2MOL_PRIOR_SHA256
        assert v["matches"] is True
        assert v["upstream_checksum_published"] is False, \
            "if upstream ever publishes one, pin THAT and stop relying on a local digest"

    @needs_prior
    def test_it_generates_valid_molecules_from_the_real_checkpoint(self):
        """REAL INFERENCE. Loads 80 MB of real weights on CPU and samples."""
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")

        a = sq.Mol2MolAdapter()
        out = a.run(_query(), k=4, seed=20261224)

        assert len(out) == 4
        ok = [x for x in out if x.status == "ok"]
        assert ok, f"the real prior produced no valid molecule: {[x.status for x in out]}"
        for x in ok:
            m = Chem.MolFromSmiles(x.product_smiles_raw)
            assert m is not None, f"status ok but unparseable: {x.product_smiles_raw!r}"
            assert m.GetNumHeavyAtoms() > 0
        # it is a REAL checkpoint, so nothing may stamp it as the stand-in
        assert all(x.checkpoint == a.checkpoint_id for x in out)
        assert "tiny-random" not in a.checkpoint_id


# =================================================================================================
# Mol2Mol reproducibility and prefix discipline.
#
# Found 2026-12-25 while answering "does the adapter generate once per query or once per K?".
# The answer to that question was "once per query", which is correct -- but the probe that
# established it also showed the adapter was NOT REPRODUCIBLE: two consecutive run() calls with an
# identical seed and an identical k returned different molecules.
#
# ROOT CAUSE, confirmed by isolating the two orderings against the real prior rather than inferred:
# run() called torch.manual_seed(seed) and THEN evaluated `model=self.load()` in the sampler's
# argument list. load() consumes RNG on its first, uncached call and is cached afterwards, so the
# first run sampled from a post-load RNG state and the second from a pre-load one. Loading before
# seeding is deterministic; seeding before loading is not.
#
# Why this mattered more than the question that found it: an unreproducible generator makes every
# number downstream unverifiable. A reviewer who re-runs the campaign gets different molecules and
# cannot tell a real regression from the seed defect.
# =================================================================================================


class TestMol2MolIsReproducible:
    """A fixed seed must mean a fixed stream, or no scored number can be re-derived."""

    def test_the_model_is_loaded_before_the_seed_is_set(self):
        """A structural guard, so the ordering cannot be reintroduced by a tidy-up.

        Checked on the AST, not on source text: a first attempt matched substrings and was fooled
        by this fix's own explanatory comment, which necessarily quotes the mistake it prevents.
        The real-weights proof lives in TestMol2MolAgainstTheRealPrior; this one runs everywhere
        and names the specific error, because the symptom (different molecules under one seed)
        looks nothing like the cause (an argument evaluated after a seed call).
        """
        import ast
        import inspect
        import textwrap
        from covalentformer_eval.adapters import sequence_based as sb

        tree = ast.parse(textwrap.dedent(inspect.getsource(sb.Mol2MolAdapter.run)))

        def _is_load(node):
            return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "load")

        def _is_seed(node):
            return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "manual_seed")

        loads = [n for n in ast.walk(tree) if _is_load(n)]
        seeds = [n for n in ast.walk(tree) if _is_seed(n)]
        assert loads, "run() no longer calls load(); re-check this guard"
        assert seeds, "run() no longer seeds torch; re-check this guard"
        assert min(n.lineno for n in loads) < min(n.lineno for n in seeds), (
            "load() must execute BEFORE torch.manual_seed(). load() consumes RNG on its first "
            "call and is cached after, so seeding first makes run 1 and run 2 sample from "
            "different RNG states under one seed.")

        # The specific shape that caused it: the load call nested inside the sampler construction,
        # where it is evaluated at call time -- after the seed line that precedes it.
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id.endswith("Sampler")):
                nested = [d for d in ast.walk(node) if _is_load(d)]
                assert not nested, (
                    "load() is being called inside the sampler's argument list, which is exactly "
                    "how it came to be evaluated after the seed call; bind it to a local first.")

    def _inline_stub(self, monkeypatch, *, perturb_on_load, span):
        """Own stubbing rather than _stub_mol2mol: that helper patches `load` itself, which is
        precisely the call whose ORDERING is under test here."""
        import sys as _sys, types, torch
        import covalentformer_eval.adapters.sequence_based as mod

        calls = {"n": 0}

        class _Batch:
            def __init__(self, out):
                self.output = out

        class _Sampler:
            def __init__(self, **kw):
                self.k = kw["batch_size"]

            def sample(self, _smilies):
                # Draws from the GLOBAL torch RNG, so a mis-ordered seed shows as different output.
                idx = torch.randint(0, span, (self.k,)).tolist()
                return _Batch([f"C{'C' * (1 + v % 5)}O" for v in idx])

        monkeypatch.setitem(_sys.modules, "reinvent", types.ModuleType("reinvent"))
        fake = types.ModuleType("reinvent.runmodes.samplers.mol2mol")
        fake.Mol2MolSampler = _Sampler
        monkeypatch.setitem(_sys.modules, "reinvent.runmodes.samplers.mol2mol", fake)

        def _load(_self):
            calls["n"] += 1
            if perturb_on_load and calls["n"] == 1:
                # Reproduces the real mechanism: the first, uncached load consumes RNG.
                torch.rand(4)
            return object()

        monkeypatch.setattr(mod.Mol2MolAdapter, "load", _load, raising=True)
        return mod, calls

    def test_two_runs_with_the_same_seed_and_budget_agree(self, monkeypatch):
        """The regression itself, over a stub that reproduces the real mechanism.

        The stub's first load consumes RNG exactly as the real one does, so this test goes RED
        against the old ordering and GREEN against the fixed one, with no checkout required.
        """
        mod, calls = self._inline_stub(monkeypatch, perturb_on_load=True, span=1000)
        ad = mod.Mol2MolAdapter(prior_path=__file__)   # a real path; applicability needs one
        q = _query()
        first = [a.raw_text for a in ad.run(q, k=6, seed=31337)]
        second = [a.raw_text for a in ad.run(q, k=6, seed=31337)]
        assert calls["n"] >= 1, "load() was never called; the stub is not wired up"
        assert first == second, (
            "the same seed and budget produced different molecules, so the generator is not "
            "reproducible and no scored number derived from it can be re-derived")

    def test_a_different_seed_still_gives_a_different_stream(self, monkeypatch):
        """Negative control. Pinning the RNG must not pin it so hard that the seed goes inert.

        Without this, seeding once at import would satisfy the test above while making every
        replicate identical -- understating variance instead of being unreproducible.
        """
        mod, _ = self._inline_stub(monkeypatch, perturb_on_load=False, span=100000)
        ad = mod.Mol2MolAdapter(prior_path=__file__)   # a real path; applicability needs one
        q = _query()
        a = [x.raw_text for x in ad.run(q, k=6, seed=1)]
        b = [x.raw_text for x in ad.run(q, k=6, seed=2)]
        assert a != b, "two different seeds gave an identical stream; the seed is not being used"
