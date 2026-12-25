"""The readiness matrix must stay true, and must stay in sync with its own generator.

Two kinds of test here, and the second kind is the important one. The first checks the files are
regenerated. The second checks the matrix cannot claim something the code contradicts -- because
a readiness matrix that drifts from reality is worse than none: it is a document whose whole
purpose is to be trusted about exactly the thing it has stopped tracking.
"""
import json
import os

import pytest

from src.sarsmith_eval.baselines import readiness as R
from src.sarsmith_eval.baselines.lm import adapters as ad
from src.sarsmith_eval.baselines.lm import checkpoints as ck

HERE = os.path.dirname(os.path.abspath(R.__file__))


#: LM METHOD ROWS, derived from the adapter registry rather than assumed.
#:
#: `ck.LM_ORDER` lists CHECKPOINT keys and the tests below used it as if it listed METHOD ids.
#: That held only while the two were one-to-one, and on 2026-12-24 they stopped being: the
#: MolOptAgent-7B checkpoint now backs TWO methods, molopt_single_turn and molact_agentic. Both
#: tests then raised StopIteration looking for a row named after a checkpoint. Deriving the
#: relationship from the registry keeps it true when a checkpoint gains another workflow.
def _lm_method_rows():
    out = []
    for spec in ad.REGISTRY.values():
        if spec.checkpoint.is_stand_in:
            continue
        row = next((r for r in R.MATRIX if r.method_id == spec.method_id), None)
        assert row is not None, (
            f"registered LM method {spec.method_id!r} has no row in the readiness matrix; a "
            "method that can be scheduled but is not tracked is how an axis goes unreported")
        out.append((spec, row))
    return out


def test_every_registered_lm_method_has_a_matrix_row():
    specs = {s.method_id for s, _ in _lm_method_rows()}
    assert specs, "no LM methods resolved; the registry lookup is broken"
    assert "molopt_single_turn" in specs and "molact_agentic" in specs



def test_markdown_and_json_are_up_to_date():
    """`python -m ...baselines.readiness` must have been re-run after editing readiness.py."""
    with open(os.path.join(HERE, "READINESS.md")) as fh:
        assert fh.read() == R.to_markdown(), (
            "READINESS.md is stale: run "
            "`python -m src.sarsmith_eval.baselines.readiness`")
    with open(os.path.join(HERE, "READINESS.json")) as fh:
        assert json.load(fh) == R.to_json(), "READINESS.json is stale: regenerate it"


def test_all_twelve_methods_are_tracked():
    """TWELVE since 2026-12-24, not eleven.

    `molact` was one row running a single-turn prompt under an agentic workflow's name. It is
    now two rows with two identities. The denominator moved with it, and this test says so
    loudly: an "11/11 ready" claim and a 12-row matrix are about different populations, and
    letting the count drift silently is how a readiness percentage improves without any work.
    """
    assert len(R.MATRIX) == 12
    ids = {r.method_id for r in R.MATRIX}
    assert len(ids) == 12
    for expected in ("random_edit", "frequent_edit", "mol2mol", "delete", "diffleop",
                     "incremental_clm", "probe", "qwen3", "chemdfm_base", "drugassist",
                     "molopt_single_turn", "molact_agentic"):
        assert expected in ids, f"{expected} is missing from the matrix"


def test_the_ambiguous_molact_id_is_not_a_tracked_method():
    """It names neither row now, so the matrix must not carry it."""
    assert "molact" not in {r.method_id for r in R.MATRIX}


def test_the_two_molopt_rows_are_separate_identities_sharing_weights():
    rows = {r.method_id: r for r in R.MATRIX}
    single, agentic = rows["molopt_single_turn"], rows["molact_agentic"]
    assert single.method_id != agentic.method_id
    assert "single-turn" in single.family.lower()
    assert "agentic" in agentic.family.lower()
    # The agentic row must not claim inference it has not done.
    assert agentic.real_inference.state == R.NOT_STARTED
    assert agentic.end_to_end.state == R.NOT_STARTED


def test_the_stand_in_is_not_counted_among_the_eleven():
    """It is evidence about the harness. Counting it would inflate every axis."""
    assert R.STAND_IN_ROW.method_id not in {r.method_id for r in R.MATRIX}
    assert "NOT a baseline" in R.STAND_IN_ROW.family


def test_every_cell_carries_evidence_or_a_named_blocker():
    for r in R.MATRIX + [R.STAND_IN_ROW]:
        for axis, c in (("a", r.implementation), ("b", r.checkpoint),
                        ("c", r.real_inference), ("d", r.end_to_end)):
            assert c.state in R._MARK, f"{r.method_id}/{axis}: unknown state {c.state}"
            if c.state in (R.DONE, R.PARTIAL):
                assert c.evidence and c.evidence != "none", (
                    f"{r.method_id}/{axis} claims {c.state} with no evidence")
            if c.state == R.BLOCKED:
                assert c.blocker and c.blocker_class, (
                    f"{r.method_id}/{axis} is BLOCKED without a named, classified blocker")
            if c.blocker:
                assert c.blocker_class in (R.CPU, R.V100, R.A100, R.EXTERNAL)


def test_no_method_claims_real_inference_its_adapter_denies():
    """The central guard: axis (c) cannot be DONE while the adapter records no verification."""
    for r in R.MATRIX:
        spec = ad.REGISTRY.get(r.method_id)
        if spec is None:
            continue
        if r.real_inference.state == R.DONE:
            assert spec.verified_against, (
                f"{r.method_id} is marked real-inference DONE but its LMMethodSpec records no "
                "backend it has run through")
        else:
            assert not spec.verified_against, (
                f"{r.method_id} records verified_against={spec.verified_against} while the matrix "
                "says its real inference is not DONE. One of the two is wrong, and a reader "
                "would believe the matrix.")


#: LM methods that have genuinely produced output from their own weights. ONE ENTRY PER REAL RUN,
#: added only together with a run record and a matrix cell that names the hardware and the result.
#: UPDATED 2026-12-24: drugassist, on a V100.
# Added deliberately, one per real run, never widened to make a suite green:
#   drugassist    2026-12-24, V100 fp16, 2,400 attempts
#   chemdfm_base  2026-12-25, A100-B bf16, 2,400 attempts (the M0 frozen control)
LM_METHODS_WITH_REAL_INFERENCE = {"drugassist", "chemdfm_base"}


def test_only_the_declared_language_models_claim_real_inference():
    """The tripwire, restated as the invariant it was protecting.

    It used to assert `real_inference != DONE` for every LM, and it FIRED AS DESIGNED on
    2026-12-24 when drugassist ran: its instruction was to update LMMethodSpec.verified_against
    and READINESS.md in the same commit and say so explicitly in the report, which was done. A
    tripwire that has fired must become the invariant rather than be deleted or relaxed, so what
    is pinned now is that the set of LMs claiming real inference is EXACTLY the declared set --
    a new claim still fails this test by name until somebody adds it here deliberately.
    """
    claiming = {spec.method_id for spec, row in _lm_method_rows()
                if row.real_inference.state == R.DONE}
    assert claiming == LM_METHODS_WITH_REAL_INFERENCE, (
        f"language models claiming real inference are {sorted(claiming)}, declared "
        f"{sorted(LM_METHODS_WITH_REAL_INFERENCE)}. If a real checkpoint genuinely ran, update "
        "LMMethodSpec.verified_against, READINESS.md and this set in the same commit, and say so "
        "explicitly in the report -- the chain being verified is not the model being run.")

    # And a claim must name the hardware it ran on, since "it ran" on an A100 and on a 16 GB V100
    # are different facts about feasibility.
    rows_by_id = {spec.method_id: row for spec, row in _lm_method_rows()}
    for key in sorted(claiming):
        ev = rows_by_id[key].real_inference.evidence
        assert "V100" in ev or "A100" in ev or "CPU" in ev, (
            f"{key} claims real inference without naming the hardware")
        assert "peak" in ev.lower(), (
            f"{key} claims real inference without a measured peak memory; feasibility on a "
            "16 GB card is the whole question for these checkpoints")


def test_the_headline_states_the_untested_part():
    """The headline must name how much is UNVERIFIED, whatever the current count is.

    UPDATED 2026-12-24, when the count stopped being zero: mol2mol ran against its real prior,
    so the old assertion ("ZERO have produced output from a real checkpoint") became false and
    had to change. It is deliberately NOT replaced with "EXACTLY ONE", which would need editing
    again on the next real run and would tempt somebody to edit the headline to match the test
    rather than the facts. What is pinned instead is the property the assertion existed to
    protect: the headline must state the real-inference count, and that count must agree with
    the matrix.
    """
    j = R.to_json()
    n_real = j["summary_counts_over_all_methods"]["real_inference"].get(R.DONE, 0)
    n_unverified = j["n_methods"] - n_real
    head = j["headline"]

    # The headline must carry the count of methods that HAVE run, in words or digits, so it can
    # never read as though more has been verified than has.
    spellings = {0: ("ZERO", "zero", "none"), 1: ("EXACTLY ONE", "exactly one", "ONE", "one"),
                 2: ("TWO", "two"), 3: ("THREE", "three")}
    assert any(w in head for w in spellings.get(n_real, (str(n_real),))) or str(n_real) in head, (
        f"the matrix records {n_real} method(s) with real inference and the headline does not "
        f"say so: {head!r}")
    assert "real checkpoint" in head, "the headline must name the real-checkpoint axis"

    md = R.to_markdown()
    assert "What is genuinely untested" in md
    if n_real == 0:
        assert "not one of the 11 methods has produced output from a real checkpoint" in md
    else:
        assert f"{n_unverified}" in md or "have not produced output from a real checkpoint" in md, (
            "the untested section must still state how many methods have NOT run")


def test_a_real_inference_claim_names_its_evidence():
    """Any row claiming real inference must say what ran, on what, with what result.

    A DONE cell on this axis is the strongest claim in the matrix, so it carries the highest
    evidence bar: a bare 'it ran' is exactly the kind of cell that survives into a paper.
    """
    for row in R.MATRIX:
        if row.real_inference.state != R.DONE:
            continue
        ev = row.real_inference.evidence
        assert len(ev) > 200, (
            f"{row.method_id} claims real inference in {len(ev)} characters; a DONE cell on this "
            "axis must record what was loaded, what was generated and how to reproduce it")
        assert "Reproduce" in ev or "pytest" in ev, (
            f"{row.method_id} claims real inference without a reproduction command")


#: LM checkpoints whose weights have actually been fetched and checksum-verified, with where.
#: UPDATED 2026-12-24: drugassist, staged on ai-gpu rather than on the machine-B volume the
#: other three are destined for.
# One entry per checkpoint actually fetched and hash-verified, added with the run that fetched it:
#   drugassist    2026-12-24, staged on the V100 box
#   chemdfm_base  2026-12-25, staged on A100-B (29.54 GB, 6 shards, per-file sha256)
DOWNLOADED_LM_CHECKPOINTS = {"drugassist", "chemdfm_base"}


def test_checkpoint_axis_matches_the_provenance_registry():
    """A row claiming recorded provenance must point at a checkpoint that actually has it.

    UPDATED 2026-12-24, when "NOT downloaded" stopped being true of all four. The assertion used
    to be `"NOT downloaded" in evidence` for every LM row, which was a statement about the state
    of the world on the day it was written rather than an invariant. What it was protecting is
    that the matrix and the registry cannot DISAGREE about whether weights exist, so that is what
    is pinned: a row says "NOT downloaded" exactly when the weights have not been downloaded, and
    a row that claims them says so with a verification.
    """
    for spec, row in _lm_method_rows():
        key = spec.checkpoint_key
        c = ck.get(key)
        assert c.revision[:12] in row.checkpoint.evidence, (
            f"{key}'s matrix cell does not quote the revision recorded in checkpoints.py")

        says_absent = "NOT downloaded" in row.checkpoint.evidence
        if key in DOWNLOADED_LM_CHECKPOINTS:
            assert not says_absent, (
                f"{key}'s weights are downloaded and the matrix still says 'NOT downloaded'")
            assert "sha256" in row.checkpoint.evidence, (
                f"{key} claims downloaded weights without naming the verification; a file that "
                "is present and unchecked is not provenance")
            assert row.checkpoint.state == R.DONE, (
                f"{key} has verified weights on disk; the checkpoint axis must be DONE")
        else:
            assert says_absent, (
                f"{key}'s weights have not been downloaded and the matrix does not say so")
            assert row.checkpoint.state != R.DONE, (
                f"{key} has no weights on disk but the checkpoint axis claims DONE")

        # `local_path` describes THIS machine. DrugAssist is staged on ai-gpu, so None is correct
        # here and the staging location lives in the checkpoint's notes, not in a path that would
        # fail to open on a checkout.
        if c.local_path is not None:
            assert not says_absent, (
                f"{key} has a local_path on this machine while the matrix says 'NOT downloaded'")
