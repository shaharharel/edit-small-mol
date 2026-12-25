"""Tests for MaxTan@K (spec §7).

The spec names its own required tests: monotone prefixes, identity=1, empty U, empty R,
duplicates, collisions, parent exclusion, and an all-miss mask independent of method order.
Each has a case here.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.sarsmith_eval.scoring.maxtan import (  # noqa: E402
    FINGERPRINT_VERSION,
    aggregate_maxtan,
    all_miss_mask,
    max_tan_at_k,
    paired_gain_over_parent,
    parent_baseline_maxtan,
)
from src.sarsmith_eval.scoring.metrics import AttemptStream  # noqa: E402

PARENT = "c1ccccc1CC(=O)N"
REF_A = "c1ccccc1CC(=O)NC"
REF_B = "Cc1ccccc1CC(=O)NC"
FAR = "C1CC1OCCOCCOCCO"


def stream(attempts, parent=PARENT, qid="q1"):
    return AttemptStream(query_id=qid, parent_smiles=parent, attempts=list(attempts))


# ---- the three semantics that are easy to invert ----------------------------


def test_empty_u_k_scores_zero_and_flags_failure():
    """Spec §7: empty U_K records 0 PLUS a failure flag -- not NA."""
    r = max_tan_at_k(stream([]), [REF_A], k=50)
    assert r.value == 0.0
    assert r.failure is True
    assert r.na is False
    assert r.scored is True, "a generation failure stays in the denominator"


def test_empty_references_are_na_not_zero():
    """Spec §7: R empty is NA -- excluded from the mean, never scored 0."""
    r = max_tan_at_k(stream([REF_A]), [], k=50)
    assert r.value is None
    assert r.na is True
    assert r.failure is False
    assert r.scored is False


def test_all_invalid_generations_count_as_failure():
    r = max_tan_at_k(stream(["not_a_smiles", "also bad"]), [REF_A], k=50)
    assert r.value == 0.0 and r.failure is True


# ---- identity and collisions -------------------------------------------------


def test_exact_recovery_scores_one_and_is_marked_identical():
    r = max_tan_at_k(stream([REF_A]), [REF_A], k=50)
    assert r.value == pytest.approx(1.0)
    assert r.exact_identity is True
    assert r.collision is False


def test_nonidentical_score_one_is_counted_as_a_collision():
    """A 1.0 that is not the same molecule is a fingerprint collision, not a hit."""
    from src.sarsmith_eval.scoring.maxtan import MaxTanResult
    res = MaxTanResult(query_id="q", k=50, value=1.0, exact_identity=False, collision=True)
    agg = aggregate_maxtan([res])
    assert agg["n_nonidentical_score_1"] == 1


def test_collision_flag_is_false_for_a_true_hit():
    r = max_tan_at_k(stream([REF_A]), [REF_A], k=50)
    agg = aggregate_maxtan([r])
    assert agg["n_nonidentical_score_1"] == 0


# ---- budget behaviour --------------------------------------------------------


def test_monotone_in_k():
    """A larger budget can only help: U_K grows with K."""
    s = stream([FAR, REF_B, REF_A])
    v1 = max_tan_at_k(s, [REF_A], k=1).value
    v2 = max_tan_at_k(s, [REF_A], k=2).value
    v3 = max_tan_at_k(s, [REF_A], k=3).value
    assert v1 <= v2 <= v3
    assert v3 == pytest.approx(1.0)


def test_duplicates_do_not_change_the_maximum():
    a = max_tan_at_k(stream([REF_B, REF_B, REF_B]), [REF_A], k=50).value
    b = max_tan_at_k(stream([REF_B]), [REF_A], k=50).value
    assert a == pytest.approx(b)


def test_duplicates_still_consume_budget():
    """U_K is the unique non-parent set within K ATTEMPTS, so repeats waste the budget."""
    s = stream([REF_B, REF_B, REF_A])
    assert max_tan_at_k(s, [REF_A], k=2).value < 1.0
    assert max_tan_at_k(s, [REF_A], k=3).value == pytest.approx(1.0)


def test_parent_is_excluded_from_u_k():
    """Copying the parent cannot score, even when the parent is similar to a reference."""
    r = max_tan_at_k(stream([PARENT, PARENT]), [REF_A], k=50)
    assert r.failure is True and r.value == 0.0


# ---- provenance and tie-breaks ----------------------------------------------


def test_winning_pair_and_attempt_rank_are_recorded():
    """The winner is stored as a CANONICAL key, which is what makes it joinable downstream."""
    from src.sarsmith_eval.molkey import mol_key
    r = max_tan_at_k(stream([FAR, REF_A]), [REF_A], k=50, reference_ids=["refA"])
    assert r.winning_generated == mol_key(REF_A).key
    assert r.winning_reference == "refA"
    assert r.attempt_rank == 2


def test_tie_breaks_prefer_exact_identity_then_earliest_attempt():
    # two references, one identical to the second generation
    r = max_tan_at_k(stream([REF_B, REF_A]), [REF_A, REF_B],
                     k=50, reference_ids=["rA", "rB"])
    assert r.value == pytest.approx(1.0)
    assert r.exact_identity is True
    # REF_B at rank 1 is also identical to reference rB, so earliest attempt wins
    assert r.attempt_rank == 1


def test_reference_ids_default_to_the_structures():
    r = max_tan_at_k(stream([REF_A]), [REF_A], k=50)
    assert r.winning_reference == REF_A


# ---- aggregation -------------------------------------------------------------


def test_aggregate_excludes_na_from_the_mean_but_counts_failures():
    rs = [
        max_tan_at_k(stream([REF_A], qid="hit"), [REF_A], k=50),      # 1.0
        max_tan_at_k(stream([], qid="fail"), [REF_A], k=50),          # 0.0, failure
        max_tan_at_k(stream([REF_A], qid="na"), [], k=50),            # NA
    ]
    agg = aggregate_maxtan(rs)
    assert agg["n_queries"] == 3
    assert agg["n_na_empty_references"] == 1
    assert agg["n_scored"] == 2
    assert agg["mean_maxtan"] == pytest.approx(0.5)   # (1.0 + 0.0) / 2
    assert agg["n_failures_empty_u_k"] == 1
    assert agg["failure_rate"] == pytest.approx(0.5)
    assert agg["fingerprint_version"] == FINGERPRINT_VERSION


def test_aggregate_with_no_scored_queries():
    agg = aggregate_maxtan([max_tan_at_k(stream([REF_A]), [], k=50)])
    assert agg["mean_maxtan"] is None
    assert agg["failure_rate"] is None


# ---- all-miss mask -----------------------------------------------------------


def test_all_miss_mask_is_independent_of_method_order():
    hits = {
        "m1": {"q1": False, "q2": True, "q3": False},
        "m2": {"q1": False, "q2": False, "q3": True},
    }
    a = all_miss_mask(hits)
    b = all_miss_mask({k: hits[k] for k in reversed(list(hits))})
    assert a == b == ["q1"]


def test_absent_query_counts_as_a_miss():
    """A method that returned nothing for a query did not hit it."""
    hits = {"m1": {"q1": False}, "m2": {}}
    assert all_miss_mask(hits) == ["q1"]


def test_all_miss_mask_empty_when_someone_hit_everything():
    hits = {"m1": {"q1": True, "q2": True}, "m2": {"q1": False, "q2": False}}
    assert all_miss_mask(hits) == []


# ---- parent baseline ---------------------------------------------------------


def test_parent_baseline_is_reported():
    v = parent_baseline_maxtan(stream([]), [REF_A])
    assert v is not None and 0.0 < v <= 1.0


def test_parent_baseline_na_without_references():
    assert parent_baseline_maxtan(stream([]), []) is None


def test_paired_gain_reports_queries_below_the_parent():
    r_good = max_tan_at_k(stream([REF_A], qid="g"), [REF_A], k=50)
    r_bad = max_tan_at_k(stream([FAR], qid="b"), [REF_A], k=50)
    base = {"g": parent_baseline_maxtan(stream([], qid="g"), [REF_A]),
            "b": parent_baseline_maxtan(stream([], qid="b"), [REF_A])}
    rep = paired_gain_over_parent([r_good, r_bad], base)
    assert rep["n_paired"] == 2
    assert rep["n_below_parent"] >= 1, "a distant generation is worse than doing nothing"
    assert rep["mean_gain"] is not None


def test_paired_gain_handles_no_overlap():
    rep = paired_gain_over_parent([], {})
    assert rep["n_paired"] == 0 and rep["mean_gain"] is None


def test_a_bare_reference_string_is_REFUSED_not_scored_against_its_characters():
    """A perfect match returned 0.0. Not a crash -- a scoring number.

    `str` satisfies `Iterable[str]`, so a single SMILES passed bare iterates as CHARACTERS and is
    scored against them. Measured before the guard: `references=REF` gave 0.0 where
    `references=[REF]` gave 1.0 on identical data.

    This is strictly worse than the `parse_completion(text, 'M2')` call that motivated the audit,
    because that one produced an error eventually. This produces a plausible zero -- and a zero on
    this axis is exactly what a genuine failure to recover anything looks like, so nothing about
    the number invites a second look.
    """
    import pytest

    from sarsmith_eval.scoring.metrics import max_tanimoto_at_k

    s = stream([REF_A])
    assert max_tanimoto_at_k(s, [REF_A], k=1) == pytest.approx(1.0)
    with pytest.raises(TypeError) as exc:
        max_tanimoto_at_k(s, REF_A, k=1)
    assert "SEQUENCE" in str(exc.value)
    assert "0.0" in str(exc.value), (
        "the refusal must name the WRONG NUMBER a bare string produces, not merely the type "
        "error; the danger is the plausible score, not the bad call")

def test_the_parent_baseline_refuses_a_bare_string_too():
    import pytest

    from sarsmith_eval.scoring.maxtan import parent_baseline_maxtan

    with pytest.raises(TypeError):
        parent_baseline_maxtan(stream([REF_A]), REF_A)

def test_the_guard_does_not_disturb_any_legitimate_sequence_type():
    """Tuples, generators and sorted() must all still work -- a guard that over-refuses is a
    different defect, and every current caller passes sorted(...)."""
    import pytest

    from sarsmith_eval.scoring.metrics import max_tanimoto_at_k

    s = stream([REF_A])
    for refs in ([REF_A], (REF_A,), sorted([REF_A]), iter([REF_A])):
        assert max_tanimoto_at_k(s, refs, k=1) == pytest.approx(1.0)

