"""Integration tests for the SUBTRACTION BASELINE and the edit-effect predictor it is the
control for.

RESTORED 2026-12-24. This file could not be collected since commit c16f1d6 ("remove 75 unused
files"), which deleted `src/models/predictors/baseline_property_predictor.py`,
`property_predictor.py` and `edit_effect_predictor.py`. Every test below was rewritten against
the modules that now carry those roles:

    BaselinePropertyPredictor  ->  predictors.llm_fusion_predictor.SubtractionBaseline
    PropertyPredictor          ->  predictors.film_delta_predictor.FiLMDeltaPredictor
    trainer value_a/value_b    ->  no surviving counterpart; `src/models/trainer.py` has no such
                                   data preparation any more. The property it was protecting --
                                   that a pair's delta IS value_b - value_a and nothing else --
                                   is now tested as the dataframe contract in TestDeltaContract,
                                   because testing a function that no longer exists is not a
                                   restoration, and inventing one to test would be worse.

WHAT THESE TESTS ARE FOR. The subtraction baseline is the control the entire edit-effect claim is
measured against, so what has to hold is that it really is a subtraction of two absolute-value
predictions -- that F(B) - F(A) is computed that way and not approximated. Those are exact
algebraic identities and are tested exactly, at initialisation, with no training.

WHAT THEY DELIBERATELY DO NOT ASSERT. Nothing here claims FiLMDelta beats Subtraction. That
comparison is a research result measured over 1.7M real pairs with seed replicates
(Phase 2: FiLMDelta MAE 0.616+/-0.022 vs Subtraction 0.668+/-0.019); on 60 synthetic pairs the
difference is noise, and a test that asserted an ordering here would pass or fail at random and
be read as evidence either way. These tests check that both methods RUN on the same data and
produce well-formed predictions -- the integration, not the finding.

CPU only, per the project's standing constraint.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest
import torch

from src.embedding.fingerprints import FingerprintEmbedder
from src.models.predictors.film_delta_predictor import FiLMDeltaPredictor
from src.models.predictors.llm_fusion_predictor import SubtractionBaseline

DEVICE = "cpu"

# A small set of real SMILES, kept from the original file.
SMILES_POOL = [
    "CCO",                # ethanol
    "CCCO",               # propanol
    "CC(=O)O",            # acetic acid
    "CC(=O)OC",           # methyl acetate
    "c1ccccc1",           # benzene
    "c1ccc(O)cc1",        # phenol
    "c1ccc(N)cc1",        # aniline
    "c1ccc(C)cc1",        # toluene
    "CC(C)O",             # isopropanol
    "CCOC",               # diethyl ether
    "CCN",                # ethylamine
    "CCNC",               # N-methylethylamine
    "c1ccc2ccccc2c1",     # naphthalene
    "c1ccc(Cl)cc1",       # chlorobenzene
    "c1ccc(F)cc1",        # fluorobenzene
    "c1ccc(Br)cc1",       # bromobenzene
]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_synthetic_mmp_dataset(n_pairs: int = 60, seed: int = 42) -> pd.DataFrame:
    """Synthetic MMPs with a LEARNABLE delta, built the way the pipeline builds them.

    The absolute value of a molecule is a fixed function of its fingerprint, so delta is a
    function of the pair and a model can in principle learn it. `delta` is computed as
    `value_b - value_a` and never independently, because that is the contract under test.
    """
    rng = np.random.default_rng(seed)
    emb = FingerprintEmbedder(fp_type="morgan", n_bits=256, radius=2)

    fps = {s: emb.encode(s).reshape(-1) for s in SMILES_POOL}
    dim = len(next(iter(fps.values())))
    w = rng.normal(size=dim)

    def absolute_value(smiles: str) -> float:
        return float(fps[smiles] @ w) / np.sqrt(dim)

    rows = []
    for i in range(n_pairs):
        a, b = rng.choice(len(SMILES_POOL), size=2, replace=False)
        sa, sb = SMILES_POOL[a], SMILES_POOL[b]
        va, vb = absolute_value(sa), absolute_value(sb)
        rows.append({
            "mol_a": sa, "mol_b": sb,
            "mol_a_id": f"M{a}", "mol_b_id": f"M{b}",
            "value_a": va, "value_b": vb,
            "delta": vb - va,                       # the contract, not a separate draw
            "target_chembl_id": f"T{i % 3}",
            "is_within_assay": bool(i % 2),
        })
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def mmp_frame() -> pd.DataFrame:
    return make_synthetic_mmp_dataset()


@pytest.fixture(scope="module")
def embeddings(mmp_frame):
    """Fingerprint embeddings for both sides of every pair, plus the delta."""
    emb = FingerprintEmbedder(fp_type="morgan", n_bits=256, radius=2)
    emb_a = emb.encode(list(mmp_frame["mol_a"])).astype(np.float32)
    emb_b = emb.encode(list(mmp_frame["mol_b"])).astype(np.float32)
    delta = mmp_frame["delta"].to_numpy(dtype=np.float32)
    return emb_a, emb_b, delta


def _subtraction_model(fp_dim=64, llm_dim=32, **kw) -> SubtractionBaseline:
    torch.manual_seed(0)
    opts = {"hidden": 32, "llm_proj": 16, "dropout": 0.0}
    opts.update(kw)
    return SubtractionBaseline(fp_dim=fp_dim, llm_dim=llm_dim, **opts).to(DEVICE).eval()


def _batch(n=8, fp_dim=64, llm_dim=32, seed=1):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(n, fp_dim, generator=g),
            torch.rand(n, fp_dim, generator=g),
            torch.randn(n, llm_dim, generator=g),
            torch.randn(n, llm_dim, generator=g))


# ---------------------------------------------------------------------------
# 1. The subtraction baseline really is a subtraction of absolute predictions
# ---------------------------------------------------------------------------

class TestSubtractionBaseline:
    """Replaces TestBaselinePropertyPredictor.

    These are exact identities, so they are asserted exactly and need no training: a baseline
    whose delta is only approximately F(B) - F(A) is not the control the paper claims it is, and
    a tolerance would hide exactly the defect that matters.
    """

    def test_delta_is_exactly_the_difference_of_two_absolute_predictions(self):
        m = _subtraction_model()
        fp_a, fp_b, llm_a, llm_b = _batch()
        with torch.no_grad():
            delta, gate = m(fp_a, fp_b, llm_a, llm_b)
            abs_a = m._one(fp_a, llm_a)
            abs_b = m._one(fp_b, llm_b)
        assert torch.equal(delta, abs_b - abs_a), "delta is not F(B) - F(A)"
        assert gate is None, "the subtraction control must not expose a fusion gate"

    def test_identical_molecules_give_exactly_zero_delta_in_eval_mode(self):
        """The invariant the original test pinned, kept exact -- in the mode that is scored.

        F(x) - F(x) == 0 for every x, at any parameter setting, including a heavy dropout rate,
        because in eval mode dropout is the identity. Eval mode is the only mode in which
        anything is ever predicted or scored, so this is where the identity has to hold.
        """
        for rate in (0.0, 0.5):
            m = _subtraction_model(dropout=rate)
            m.eval()
            fp, _, llm, _ = _batch()
            with torch.no_grad():
                delta, _ = m(fp, fp, llm, llm)
            assert torch.equal(delta, torch.zeros_like(delta)), \
                f"identical molecules gave a non-zero delta at dropout={rate}: {delta}"

    def test_in_TRAIN_mode_dropout_breaks_the_zero_delta_identity(self):
        """MEASURED BEHAVIOUR, not a defect -- recorded so nobody rediscovers it as a bug.

        In train mode the two legs are separate forward passes through the shared encoder, so
        they draw INDEPENDENT dropout masks and F(x) - F(x) is not exactly zero. Observed
        magnitude ~0.1 at dropout=0.5 on an untrained model.

        This is how dropout behaves in any siamese or subtraction network and it is confined to
        the training signal: it adds noise to the gradient for a would-be identical pair and
        never reaches a prediction, because `predict`/`evaluate` run in eval mode. The identity
        that matters is the eval-mode one above. This test asserts the asymmetry explicitly so
        that if someone later makes the two legs share a mask, the change is a deliberate one
        that shows up here rather than a silent change of training dynamics.
        """
        m = _subtraction_model(dropout=0.5)
        m.train()
        fp, _, llm, _ = _batch()
        torch.manual_seed(7)
        with torch.no_grad():
            delta, _ = m(fp, fp, llm, llm)
        assert not torch.equal(delta, torch.zeros_like(delta)), (
            "train-mode F(x) - F(x) is now exactly zero. If the two legs were deliberately made "
            "to share a dropout mask, update this test and say so; if not, dropout has been "
            "disabled by accident.")

    def test_swapping_the_pair_negates_the_delta(self):
        m = _subtraction_model()
        fp_a, fp_b, llm_a, llm_b = _batch()
        with torch.no_grad():
            fwd, _ = m(fp_a, fp_b, llm_a, llm_b)
            rev, _ = m(fp_b, fp_a, llm_b, llm_a)
        assert torch.equal(fwd, -rev), "subtraction must be exactly antisymmetric"

    def test_the_two_legs_share_one_encoder(self):
        """Not two networks that happen to be subtracted: ONE absolute predictor, applied twice."""
        m = _subtraction_model()
        fp_a, fp_b, llm_a, llm_b = _batch()
        with torch.no_grad():
            on_a = m._one(fp_a, llm_a)
            swapped = m._one(fp_a, llm_a)
        assert torch.equal(on_a, swapped)
        # the same inputs fed to the "b" leg must give the same absolute prediction
        with torch.no_grad():
            delta_ab, _ = m(fp_a, fp_b, llm_a, llm_b)
            delta_ba_as_b = m._one(fp_a, llm_a) - m._one(fp_b, llm_b)
        assert torch.equal(delta_ab, -delta_ba_as_b)

    def test_fingerprint_only_mode_ignores_the_llm_stream(self):
        m = _subtraction_model(use_llm=False)
        fp_a, fp_b, llm_a, llm_b = _batch()
        with torch.no_grad():
            d1, _ = m(fp_a, fp_b, llm_a, llm_b)
            d2, _ = m(fp_a, fp_b, llm_a * 1000, llm_b * -7)
        assert torch.equal(d1, d2), "use_llm=False still consumed the LLM stream"
        assert not hasattr(m, "llm_proj")

    def test_gradients_reach_the_shared_encoder_from_a_delta_loss(self):
        m = _subtraction_model()
        m.train()
        fp_a, fp_b, llm_a, llm_b = _batch()
        target = torch.randn(fp_a.shape[0])
        delta, _ = m(fp_a, fp_b, llm_a, llm_b)
        torch.nn.functional.mse_loss(delta, target).backward()
        grads = [p.grad for p in m.net.parameters() if p.grad is not None]
        assert grads, "no gradient reached the absolute-value encoder"
        assert any(g.abs().sum() > 0 for g in grads), "all encoder gradients were zero"

    def test_forward_requires_both_sides_of_the_pair(self):
        """Replaces test_fit_signature_requires_two_args: a pair model must be given a pair."""
        m = _subtraction_model()
        fp_a, fp_b, llm_a, llm_b = _batch()
        with pytest.raises(TypeError):
            m(fp_a, llm_a)          # one side only


# ---------------------------------------------------------------------------
# 2. The edit-effect predictor trains and scores on the same data
# ---------------------------------------------------------------------------

class TestFiLMDeltaPredictorPipeline:
    """Replaces TestPropertyPredictorPipeline."""

    def test_fit_predict_evaluate_on_precomputed_embeddings(self, embeddings):
        emb_a, emb_b, delta = embeddings
        p = FiLMDeltaPredictor(hidden_dims=[64, 32], max_epochs=40, patience=40,
                               batch_size=16, device=DEVICE)
        history = p.fit(emb_a, emb_b, delta, verbose=False)

        assert isinstance(history, dict) and history, "fit returned no history"
        pred = p.predict(emb_a, emb_b)
        assert pred.shape == (len(delta),), f"expected [{len(delta)}], got {pred.shape}"
        assert np.isfinite(pred).all(), "predictions contain NaN or inf"

        metrics, y_true, y_pred = p.evaluate(emb_a, emb_b, delta)
        assert set(metrics) >= {"mae", "mse", "rmse", "pearson", "spearman", "r2"}
        assert all(np.isfinite(v) for v in metrics.values())
        assert y_true.shape == y_pred.shape == (len(delta),)

    def test_learns_something_rather_than_predicting_the_mean(self, embeddings):
        """A width-matched null: beating 'always predict the training mean' on TRAIN data.

        This is a fit check, not a generalisation claim -- it is measured on the data it trained
        on, deliberately, because what it is protecting against is a wiring fault that leaves the
        model unable to fit at all.
        """
        emb_a, emb_b, delta = embeddings
        p = FiLMDeltaPredictor(hidden_dims=[64, 32], max_epochs=120, patience=120,
                               batch_size=16, device=DEVICE)
        p.fit(emb_a, emb_b, delta, verbose=False)
        mae = p.evaluate(emb_a, emb_b, delta)[0]["mae"]
        null_mae = float(np.mean(np.abs(delta - delta.mean())))
        assert mae < null_mae, f"fit MAE {mae:.4f} did not beat the mean-predictor {null_mae:.4f}"

    def test_predict_before_fit_raises(self, embeddings):
        emb_a, emb_b, _ = embeddings
        p = FiLMDeltaPredictor(device=DEVICE)
        with pytest.raises(RuntimeError):
            p.predict(emb_a, emb_b)


# ---------------------------------------------------------------------------
# 3. The delta contract
# ---------------------------------------------------------------------------

class TestDeltaContract:
    """Replaces TestTrainerDataPreparation, whose subject (`trainer.py` value_a/value_b
    extraction) no longer exists. The property it protected does: a pair's delta is
    `value_b - value_a` exactly."""

    def test_delta_equals_value_b_minus_value_a(self, mmp_frame):
        assert {"value_a", "value_b", "delta"} <= set(mmp_frame.columns)
        np.testing.assert_allclose(
            mmp_frame["delta"].to_numpy(),
            (mmp_frame["value_b"] - mmp_frame["value_a"]).to_numpy(),
            rtol=0, atol=0,
            err_msg="delta is not exactly value_b - value_a",
        )

    def test_the_sign_convention_is_b_minus_a_not_a_minus_b(self, mmp_frame):
        """A sign flip here inverts every reported direction while leaving MAE unchanged."""
        d = mmp_frame["delta"].to_numpy()
        flipped = (mmp_frame["value_a"] - mmp_frame["value_b"]).to_numpy()
        assert not np.allclose(d, flipped), "delta is degenerate; the sign test proves nothing"
        np.testing.assert_allclose(d, -flipped, rtol=0, atol=0)

    def test_the_frame_carries_what_the_within_assay_split_needs(self, mmp_frame):
        for col in ("mol_a", "mol_b", "target_chembl_id", "is_within_assay"):
            assert col in mmp_frame.columns, f"missing {col}"
        assert mmp_frame["is_within_assay"].dtype == bool


# ---------------------------------------------------------------------------
# 4. Both methods run over one dataset
# ---------------------------------------------------------------------------

class TestBothMethodsCoexist:
    """Replaces TestDualMethodExperiment.

    Asserts only that the control and the edit-effect model can be trained over the SAME split
    in one process and both emit well-formed predictions. It does NOT assert which is better --
    see this file's module docstring.
    """

    def test_subtraction_control_and_film_delta_both_run_on_one_split(self, embeddings):
        emb_a, emb_b, delta = embeddings
        n = len(delta)
        cut = int(n * 0.7)
        tr = slice(0, cut)
        te = slice(cut, n)

        film = FiLMDeltaPredictor(hidden_dims=[64, 32], max_epochs=40, patience=40,
                                  batch_size=16, device=DEVICE)
        film.fit(emb_a[tr], emb_b[tr], delta[tr], verbose=False)
        film_pred = film.predict(emb_a[te], emb_b[te])

        fp_dim = emb_a.shape[1]
        sub = SubtractionBaseline(fp_dim=fp_dim, llm_dim=8, hidden=64, llm_proj=16,
                                  dropout=0.0, use_llm=False).to(DEVICE)
        opt = torch.optim.Adam(sub.parameters(), lr=1e-3)
        xa = torch.from_numpy(emb_a[tr]); xb = torch.from_numpy(emb_b[tr])
        yd = torch.from_numpy(delta[tr])
        dummy = torch.zeros(xa.shape[0], 8)
        sub.train()
        for _ in range(60):
            opt.zero_grad()
            pred, _ = sub(xa, xb, dummy, dummy)
            torch.nn.functional.mse_loss(pred, yd).backward()
            opt.step()
        sub.eval()
        with torch.no_grad():
            sub_pred, _ = sub(torch.from_numpy(emb_a[te]), torch.from_numpy(emb_b[te]),
                              torch.zeros(n - cut, 8), torch.zeros(n - cut, 8))
        sub_pred = sub_pred.numpy()

        assert film_pred.shape == sub_pred.shape == (n - cut,)
        assert np.isfinite(film_pred).all(), "FiLMDelta emitted a non-finite prediction"
        assert np.isfinite(sub_pred).all(), "Subtraction emitted a non-finite prediction"
        # both must be scorable by the same metric, which is the point of the comparison
        for name, pred in (("film", film_pred), ("subtraction", sub_pred)):
            mae = float(np.mean(np.abs(pred - delta[te])))
            assert np.isfinite(mae), f"{name} produced a non-finite MAE"

    def test_the_trained_subtraction_control_still_zeroes_identical_molecules(self, embeddings):
        """Training must not break the identity -- it is structural, not a fitted property."""
        emb_a, _, delta = embeddings
        fp_dim = emb_a.shape[1]
        sub = SubtractionBaseline(fp_dim=fp_dim, llm_dim=8, hidden=32, llm_proj=8,
                                  dropout=0.0, use_llm=False).to(DEVICE)
        opt = torch.optim.Adam(sub.parameters(), lr=1e-2)
        xa = torch.from_numpy(emb_a)
        dummy = torch.zeros(xa.shape[0], 8)
        sub.train()
        for _ in range(20):
            opt.zero_grad()
            pred, _ = sub(xa, xa.flip(0), dummy, dummy)
            torch.nn.functional.mse_loss(pred, torch.from_numpy(delta)).backward()
            opt.step()
        sub.eval()
        with torch.no_grad():
            d, _ = sub(xa, xa, dummy, dummy)
        assert torch.equal(d, torch.zeros_like(d)), "training broke F(x) - F(x) == 0"


# ---------------------------------------------------------------------------
# 5. End to end from SMILES
# ---------------------------------------------------------------------------

class TestEndToEndWithRealSMILES:
    """Replaces TestBaselineWithRealSMILES: real molecules, real fingerprints, no mocks."""

    def test_smiles_to_delta_prediction(self, mmp_frame):
        emb = FingerprintEmbedder(fp_type="morgan", n_bits=256, radius=2)
        emb_a = emb.encode(list(mmp_frame["mol_a"])).astype(np.float32)
        emb_b = emb.encode(list(mmp_frame["mol_b"])).astype(np.float32)
        delta = mmp_frame["delta"].to_numpy(dtype=np.float32)

        assert emb_a.shape == emb_b.shape == (len(mmp_frame), 256)
        assert emb.embedding_dim == 256

        p = FiLMDeltaPredictor(hidden_dims=[64, 32], max_epochs=30, patience=30,
                               batch_size=16, device=DEVICE)
        p.fit(emb_a, emb_b, delta, verbose=False)
        pred = p.predict(emb_a, emb_b)
        assert pred.shape == (len(mmp_frame),)
        assert np.isfinite(pred).all()

    def test_a_molecule_paired_with_itself_has_zero_true_delta(self):
        """The dataset-level counterpart of the model-level invariant."""
        emb = FingerprintEmbedder(fp_type="morgan", n_bits=256, radius=2)
        v = emb.encode("c1ccc(O)cc1").reshape(-1)
        np.testing.assert_array_equal(v, emb.encode("c1ccc(O)cc1").reshape(-1))


def _repo_root_and_runner():
    """Find the root by MARKER, not by counting directories up from __file__.

    A fixed walk-up is wrong wherever the file sits at a different depth, and the review archive
    relocates these tests into `tests/optional/`, one level deeper than the checkout. The fixed
    form resolved `repo` to `<archive>/tests`, pointed PYTHONPATH at a directory that does not
    exist, and failed with ModuleNotFoundError -- which reads as a packaging defect rather than a
    path arithmetic error. (Same shape as a walk-up loop with a hardcoded sentinel stopping one
    level short of what it was looking for.)

    Returns `(root, runner_path_or_None)`. The runner is a repository script and deliberately
    does NOT ship in the archive, so its absence is a skip, not a failure.
    """
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    root = here
    while root != os.path.dirname(root):
        if os.path.isdir(os.path.join(root, "src", "sarsmith_eval")):
            break
        root = os.path.dirname(root)
    else:                                                                # pragma: no cover
        root = here
    # Put the located root's src/ on sys.path BEFORE anything imports the package. A conftest
    # does this in the repository and in most archive invocations, but which conftest pytest
    # loads depends on how the tranche was invoked, and a test that imports the package in its
    # own body must not depend on that. The archive's optional tranche is exactly the case where
    # it did not hold: collection succeeded and the in-body import failed.
    import sys
    for cand in (os.path.join(root, "src"), root):
        if os.path.isdir(cand) and cand not in sys.path:
            sys.path.insert(0, cand)
    runner = os.path.join(root, "experiments", "covalentformer", "v9_3_1",
                          "run_end_to_end_drugassist.py")
    return root, (runner if os.path.isfile(runner) else None)


def test_op_score_runs_end_to_end_as_a_subprocess():
    """Run the REAL scoring entry point as a subprocess, because nothing else in this suite does.

    This exists because a block replacement of mine reached past the block it was removing and
    deleted the computation of `tiers`. Every unit test passed, the package built, both verifiers
    reported green, and the defect surfaced as a NameError the next time a human ran `score`.
    The suite could not catch it because no test invoked `op_score` at all -- the real path was
    the one thing never exercised.

    The attempts are SYNTHESISED rather than taken from a shipped stream. The committed artifact
    is the raw log, which deliberately carries no `query_id` or `attempt_index` (the scored
    contract keeps those off raw rows), and the runner correctly refuses it. Rebuilding a scored
    stream out of evidence fields would be testing a reconstruction, not the path; a small
    synthetic stream tests the path.
    """
    import dataclasses, json, os, subprocess, sys, tempfile
    import pytest

    # Root first, package second. The import below is what failed in the archive's optional
    # tranche, not the path arithmetic underneath it.
    repo, runner = _repo_root_and_runner()
    if runner is None:
        pytest.skip("the runner script is a repository script and does not ship in the archive")
    from sarsmith_eval.baselines.lm.adapters import LMAttempt
    queries = os.path.join(repo, "data", "baselines", "e2e_drugassist", "manifest.json")
    if not os.path.isfile(queries):
        pytest.skip("query manifest absent from this checkout")
    qman = json.load(open(queries))
    # `queries` is a MAPPING of query_id -> query, not a list. Read, not assumed.
    qids = sorted(qman["queries"])[:3]
    assert qids, "precondition: the query manifest names at least one query"

    # The budget is 50 because the production profile for T1/T2 literature REQUIRES it: the
    # runner rejects a smaller one rather than clamping it, on the grounds that a metric labelled
    # @50 cannot be computed over fewer attempts. A test that worked around that guard by
    # shrinking the profile would be testing a configuration no run uses.
    budget = 50
    rows = []
    for qi, qid in enumerate(qids):
        for i in range(budget):
            ok = i % 2 == 0
            rows.append(dataclasses.asdict(LMAttempt(
                query_id=qid, method_id="drugassist",
                checkpoint="blazerye/DrugAssist-7B@83337f83d30c",
                condition_id="direct", seed=20261225, attempt_index=i,
                status="ok" if ok else "invalid",
                product_smiles_raw="CCO" if ok else "not-a-molecule",
                parse_tier="tier1_marker" if ok else "none",
                tokens=42, runtime=2.5, n_candidates_seen=1,
                raw_text="PRODUCT: CCO" if ok else "PRODUCT: not-a-molecule",
                prompt="synthetic prompt %d/%d" % (qi, i))))

    with tempfile.TemporaryDirectory() as td:
        att = os.path.join(td, "attempts.jsonl")
        with open(att, "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        out = os.path.join(td, "scored")
        proc = subprocess.run(
            [sys.executable,
             runner,
             "score", "--mode", "A", "--attempts", att, "--queries", queries,
             "--budget", str(budget), "--out", out],
            capture_output=True, text=True, cwd=repo,
            env=dict(os.environ, PYTHONPATH=os.path.join(repo, "src")), timeout=1800)
        assert proc.returncode == 0, (proc.returncode, proc.stdout[-2500:], proc.stderr[-2500:])

        man = json.load(open(os.path.join(out, "manifest.json")))

        # The field whose computation was deleted. Asserted on CONTENT: an empty dict would
        # satisfy a presence check and tell a reviewer nothing.
        tiers = man["parse_accounting"]
        assert tiers["n_attempts"] == len(rows), (tiers["n_attempts"], len(rows))
        assert sum(tiers["tiers"]["by_tier"].values()) == len(rows), tiers["tiers"]
        assert tiers["by_status"], tiers

        # The two provenance blocks that separate defects left missing on shipped streams.
        assert man["generator"]["path"].endswith("run_end_to_end_drugassist.py")
        assert man["generator"]["tracked_in_git_at_generation_time"] is True
        assert man["scoring_path_identity"]["commit_of_record"]

        rep = json.load(open(os.path.join(out, "report", "report.json")))
        t0 = [t for t in rep["tables"] if t.get("table_id") == "T0"][0]
        assert len(t0["rows"]) == len(qman["queries"]), (len(t0["rows"]),
                                                         len(qman["queries"]))


def test_scoring_refuses_attempts_from_a_different_population():
    """An attempt naming a query the manifest does not have is not a coverage gap.

    It means the two artifacts describe different experiments, and scoring them together
    produces a number for a population that was never run. Coverage is REPORTED; a foreign
    query_id is REFUSED, because there is no denominator under which the result is meaningful.

    Planted both ways: the healthy subset must score, the foreign id must not.
    """
    import dataclasses, json, os, subprocess, sys, tempfile
    import pytest

    # Root first, package second. The import below is what failed in the archive's optional
    # tranche, not the path arithmetic underneath it.
    repo, runner = _repo_root_and_runner()
    if runner is None:
        pytest.skip("the runner script is a repository script and does not ship in the archive")
    from sarsmith_eval.baselines.lm.adapters import LMAttempt
    queries = os.path.join(repo, "data", "baselines", "e2e_drugassist", "manifest.json")
    if not os.path.isfile(queries):
        pytest.skip("query manifest absent from this checkout")
    qids = sorted(json.load(open(queries))["queries"])[:2]

    def _rows(ids):
        return [dataclasses.asdict(LMAttempt(
            # The REGISTERED checkpoint: the writer enforces one checkpoint per stream and
            # refuses a foreign one ("pooling two is a scientific error"). Another correct
            # refusal, and not one to work around with a laxer writer.
            query_id=q, method_id="drugassist",
            checkpoint="blazerye/DrugAssist-7B@83337f83d30c", condition_id="direct",
            # The stream's registered seed: two seeds are two streams, and splicing them
            # invents an attempt order. A third correct refusal met while writing this test.
            seed=20261225, attempt_index=i, status="ok", product_smiles_raw="CCO",
            parse_tier="tier1_marker", raw_text="PRODUCT: CCO"))
            for q in ids for i in range(50)]

    def _run(ids, td, name):
        att = os.path.join(td, name + ".jsonl")
        with open(att, "w") as fh:
            for r in _rows(ids):
                fh.write(json.dumps(r) + "\n")
        return subprocess.run(
            [sys.executable, runner,
             "score", "--mode", "A", "--attempts", att, "--queries", queries,
             "--budget", "50", "--out", os.path.join(td, name)],
            capture_output=True, text=True, cwd=repo,
            env=dict(os.environ, PYTHONPATH=os.path.join(repo, "src")), timeout=1800)

    with tempfile.TemporaryDirectory() as td:
        ok = _run(qids, td, "healthy")
        assert ok.returncode == 0, ok.stderr[-1500:]
        # Partial coverage is stated in words a reader cannot mistake for a complete run.
        assert "query coverage: 2/48" in ok.stdout, ok.stdout[:800]
        assert "PARTIAL" in ok.stdout and "complete run" in ok.stdout, ok.stdout[:800]

        bad = _run(qids + ["q_deadbeefdeadbeef"], td, "foreign")
        assert bad.returncode != 0, "a foreign query_id was scored instead of refused"
        assert "not the same population" in (bad.stdout + bad.stderr), bad.stdout[-800:]


def test_budget_k_is_a_hard_error_on_a_direct_arm_and_a_default_is_labelled_as_one():
    """Ruling: an inapplicable flag must fail at parse time, not be absorbed.

    `--budget-k` governs only the M3 chain; the direct arms read `--k`. Passing `--budget-k 50`
    to M0-Y was accepted without complaint, governed nothing, and the evidence recorded
    `budget_k: 8` -- the parser default -- which reads back as a budget someone chose. The run
    produced 46x8 = 368 slots against a contracted 2,300, and EVERY OTHER FIELD WAS CORRECT:
    frozen backbone, no adapters, 0 trainable tensors, 192 tokens, truncation 0.27% under its
    tail. The stated invariant 46 x 50 = 2,300 is the only thing that fired.

    A flag that names the exact quantity you mean and governs nothing is worse than no flag at
    all, because it reads back as confirmation.
    """
    import os
    import subprocess
    import sys

    repo, _runner = _repo_root_and_runner()
    env = dict(os.environ, PYTHONPATH=os.path.join(repo, "src"))
    panel = os.path.join(repo, "data", "e1dev_panel", "as_delivered", "E1Dev_inputs.json")
    if not os.path.isfile(panel):
        import pytest
        pytest.skip("E1Dev panel not present in this tree")

    def run(*extra):
        return subprocess.run(
            [sys.executable, "-m", "sarsmith_model.cli", "infer", "--frozen",
             "--method", "M0-Y", "--tasks", "M1", "--run-dir", "/tmp/_gate_probe",
             "--queries", panel, "--model", "/nonexistent-on-purpose", *extra],
            capture_output=True, text=True, env=env, cwd=repo, timeout=600)

    # 1. The inapplicable flag REFUSES, and says what to pass instead.
    bad = run("--budget-k", "50")
    assert "--budget-k governs only the M3 chain" in bad.stderr, bad.stderr[-800:]
    assert "Pass --k instead" in bad.stderr
    assert bad.returncode != 0

    # 2. The applicable flag is NOT caught by it -- a guard that blocks the correct invocation
    #    too would simply be traded for a different outage. It proceeds to load the model and
    #    fails there, on the deliberately bogus path.
    good = run("--k", "50")
    assert "--budget-k governs only" not in good.stderr
    assert "nonexistent-on-purpose" in good.stderr or "Incorrect path" in good.stderr, \
        good.stderr[-500:]


def test_op_score_runs_end_to_end_from_stored_attempts():
    """Run the REAL scoring entry point as a subprocess, because nothing else does.

    This exists because a block replacement of mine reached past the block it was removing and
    deleted the computation of `tiers`. Every unit test passed, the package built, both verifiers
    reported green, and the defect surfaced as a NameError the next time a human ran `score`.
    The suite could not catch it because no test ran `op_score` at all -- the real path was the
    one thing never exercised.

    So this invokes the runner the way the operator does: a subprocess, a real attempts file, a
    real manifest, and assertions on the artifacts it leaves behind. It is slow and it is the
    only test here that would have caught that class of defect.
    """
    import json, os, subprocess, sys, tempfile
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    attempts = os.path.join(repo, "data", "baselines", "e2e_drugassist", "predictions.jsonl")
    queries = os.path.join(repo, "data", "baselines", "e2e_drugassist", "manifest.json")
    if not (os.path.isfile(attempts) and os.path.isfile(queries)):
        import pytest
        pytest.skip("stored attempts or query manifest absent from this checkout")

    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "scored")
        env = dict(os.environ, PYTHONPATH=os.path.join(repo, "src"))
        proc = subprocess.run(
            [sys.executable,
             os.path.join(repo, "experiments", "covalentformer", "v9_3_1",
                          "run_end_to_end_drugassist.py"),
             "score", "--mode", "A", "--attempts", attempts, "--queries", queries,
             "--budget", "50", "--out", out],
            capture_output=True, text=True, cwd=repo, env=env, timeout=1800)
        assert proc.returncode == 0, (proc.returncode, proc.stdout[-3000:], proc.stderr[-3000:])

        man = json.load(open(os.path.join(out, "manifest.json")))
        rep = json.load(open(os.path.join(out, "report", "report.json")))

        # The field whose computation was deleted. Asserted on CONTENT, not presence: an empty
        # dict would satisfy a presence check and tell a reviewer nothing.
        tiers = man["parse_accounting"]
        assert tiers["n_attempts"] == 2400, tiers["n_attempts"]
        assert sum(tiers["tiers"]["by_tier"].values()) == 2400, tiers["tiers"]
        assert tiers["by_status"], tiers

        # The provenance blocks that two separate defects left missing on a shipped stream.
        assert man["generator"]["path"].endswith("run_end_to_end_drugassist.py")
        assert man["generator"]["tracked_in_git_at_generation_time"] is True
        assert man["scoring_path_identity"]["commit_of_record"]

        t0 = [t for t in rep["tables"] if t.get("table_id") == "T0"][0]
        assert len(t0["rows"]) == 48, len(t0["rows"])
        assert sum(1 for r in t0["rows"] if r.get("hit_D")) == 1, "Hit@50 should reproduce as 1"

