"""Deterministic tests for the v2 scoring core.

The central case is the worked fixture in spec §3, which pins the semantics exactly:

    X is parent, D={a,b}, S={a,b,c,d}, P={a,b,c,d,e}. First five attempts invalid, X, c, c, e
    give direct 0/0, series 1/0.25, paper 1/0.40 for Hit/Recall. Unique non-parent yield is 2/5.

Concrete molecules stand in for the letters; the arithmetic is what is being checked.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.covalentformer_eval.molkey import (  # noqa: E402
    accept_generated,
    mol_key,
    scaffold_key,
)
from src.covalentformer_eval.scoring.metrics import (  # noqa: E402
    AttemptStream,
    max_tanimoto_at_k,
    parent_distance_summary,
    score_query,
    unique_non_parent,
)

# The fixture's cast. Distinct, valid, single-fragment molecules.
X = "c1ccccc1"                  # parent
A = "c1ccc(C)cc1"               # a
Bm = "c1ccc(CC)cc1"             # b
C = "c1ccc(CCC)cc1"             # c
D_ = "c1ccc(CCCC)cc1"           # d
E = "c1ccc(CCCCC)cc1"           # e


def k(s):
    return mol_key(s).key


@pytest.fixture
def refs():
    return {
        "D": {k(A), k(Bm)},
        "S": {k(A), k(Bm), k(C), k(D_)},
        "P": {k(A), k(Bm), k(C), k(D_), k(E)},
    }


def test_spec_worked_fixture(refs):
    """The exact numbers written into spec §3."""
    stream = AttemptStream(
        query_id="q1",
        parent_smiles=X,
        attempts=["not_a_molecule", X, C, C, E],
    )
    s = score_query(stream, refs, k=5)

    # U_K is {c, e}: the invalid string, the parent copy and the duplicate c are all dropped.
    assert s.u_k == [k(C), k(E)]

    assert s.hit["D"] == 0
    assert s.recall["D"] == 0.0
    assert s.hit["S"] == 1
    assert s.recall["S"] == pytest.approx(0.25)     # 1 of 4
    assert s.hit["P"] == 1
    assert s.recall["P"] == pytest.approx(0.40)     # 2 of 5

    assert s.non_parent_yield == pytest.approx(2 / 5)


def test_no_backfill_of_wasted_attempts(refs):
    """Invalid strings, parent copies and duplicates consume their slot."""
    stream = AttemptStream("q", X, ["", X, C, C, "junk("])
    u, n_valid, n_parent, n_invalid = unique_non_parent(stream, 5)
    assert u == [k(C)]
    assert n_valid == 3          # X, C, C parse; "" and "junk(" do not
    assert n_parent == 1
    assert n_invalid == 2
    s = score_query(stream, refs, k=5)
    assert s.validity == pytest.approx(3 / 5)
    assert s.non_parent_yield == pytest.approx(1 / 5)


def test_empty_reference_is_unavailable_not_zero():
    """A missing level scores None. Treating it as 0 would invent a failure."""
    stream = AttemptStream("q", X, [A, Bm])
    s = score_query(stream, {"D": {k(A)}, "S": set(), "P": None}, k=2)
    assert s.hit["D"] == 1
    assert s.hit["S"] is None and s.recall["S"] is None
    assert s.hit["P"] is None and s.recall["P"] is None
    assert s.series_only_hit is None      # cannot be judged without S


def test_series_only_and_paper_only_flags(refs):
    """A hit beyond the direct set is reported as such."""
    stream = AttemptStream("q", X, [C])            # c is in S and P, not in D
    s = score_query(stream, refs, k=1)
    assert s.series_only_hit is True
    assert s.paper_only_hit is False

    stream2 = AttemptStream("q", X, [E])           # e is only in P
    s2 = score_query(stream2, refs, k=1)
    assert s2.series_only_hit is False
    assert s2.paper_only_hit is True


def test_prefix_reading_is_monotone(refs):
    """Hit@K cannot fall as K grows: prefixes are nested."""
    stream = AttemptStream("q", X, ["junk", "junk", C, A, E])
    hits = [score_query(stream, refs, k=kk).hit["D"] for kk in (1, 10, 50)]
    assert hits == [0, 1, 1]


def test_disconnected_output_is_rejected_not_repaired():
    """Spec §2 rejects disconnected outputs; silently keeping the largest fragment would
    credit the model for a molecule it did not emit."""
    mk = accept_generated("c1ccccc1.[Na+]")
    assert not mk.ok
    assert mk.reason == "disconnected"
    assert mk.n_fragments == 2
    # the same string still has a readable identity for reference-side use
    assert mol_key("c1ccccc1.[Na+]").ok


def test_stereo_is_never_stripped_for_exact_scoring():
    """Enantiomers are different molecules at the exact-match level."""
    r = mol_key("C[C@H](N)C(=O)O").key
    s = mol_key("C[C@@H](N)C(=O)O").key
    assert r != s
    stream = AttemptStream("q", X, ["C[C@H](N)C(=O)O"])
    sc = score_query(stream, {"D": {s}}, k=1)
    assert sc.hit["D"] == 0      # the opposite enantiomer is not a hit


def test_charge_and_isotope_preserved():
    assert mol_key("CC(=O)[O-]").key != mol_key("CC(=O)O").key
    assert mol_key("[13CH4]").key != mol_key("C").key


def test_scaffold_strips_stereo_but_exact_key_does_not():
    a = scaffold_key("C[C@H]1CCCCC1c1ccccc1")
    b = scaffold_key("C[C@@H]1CCCCC1c1ccccc1")
    assert a is not None and a == b


def test_acyclic_scaffold_is_unclassified_not_empty_string():
    """Spec §2: keep empty scaffolds separate and unclassified."""
    assert scaffold_key("CCCCO") is None
    assert scaffold_key("c1ccccc1") is not None


def test_invalid_and_empty_rejected():
    for bad in ("", "   ", "C(C)(C)(C)(C)C", "not_smiles"):
        assert not accept_generated(bad).ok


def test_max_tanimoto_is_diagnostic_only(refs):
    """It reports a number but is not wired into hit/recall."""
    stream = AttemptStream("q", X, [C])
    mt = max_tanimoto_at_k(stream, refs["P"], k=1)
    assert mt is not None and 0.0 < mt <= 1.0
    s = score_query(stream, refs, k=1)
    assert s.hit["D"] == 0       # high similarity to D members earns nothing


def test_max_tanimoto_exact_match_is_one(refs):
    stream = AttemptStream("q", X, [A])
    assert max_tanimoto_at_k(stream, refs["D"], k=1) == pytest.approx(1.0)


def test_max_tanimoto_zero_not_none_without_candidates(refs):
    """Spec §7: producing nothing scores 0 and is a FAILURE; only an empty R is NA.

    The shim previously returned None here, which quietly removed generation failures from the
    mean's denominator.
    """
    stream = AttemptStream("q", X, ["junk"])
    assert max_tanimoto_at_k(stream, refs["D"], k=1) == 0.0


def test_max_tanimoto_none_only_for_empty_references():
    stream = AttemptStream("q", X, [A])
    assert max_tanimoto_at_k(stream, [], k=1) is None


def test_training_novelty(refs):
    stream = AttemptStream("q", X, [C, E])
    s = score_query(stream, refs, k=2, training_keys={k(C)})
    assert s.training_novelty == pytest.approx(0.5)


def test_internal_diversity_needs_two(refs):
    assert score_query(AttemptStream("q", X, [C]), refs, k=1).internal_diversity is None
    d = score_query(AttemptStream("q", X, [C, E]), refs, k=2).internal_diversity
    assert d is not None and 0.0 <= d <= 1.0


def test_parent_distance_summary_shape():
    out = parent_distance_summary(AttemptStream("q", X, [A, Bm, C]), k=3)
    assert out["median_dist"] is not None
    assert out["median_abs_dheavy"] is not None
    assert out["iqr_dist"] >= 0.0


def test_duplicate_keys_deduped_within_query(refs):
    """Two spellings of one molecule count once."""
    stream = AttemptStream("q", X, ["c1ccc(C)cc1", "Cc1ccccc1"])
    s = score_query(stream, refs, k=2)
    assert len(s.u_k) == 1
    assert s.uniqueness == pytest.approx(0.5)   # 1 distinct of 2 valid


# ---- episode recovery as a named level (approved 2026-12-23) -----------------


def test_reference_levels_include_episode_and_series_separately():
    from src.covalentformer_eval.scoring.metrics import REFERENCE_LEVELS
    assert REFERENCE_LEVELS == ("D", "E", "S", "P")


def test_episode_level_is_scored(refs):
    """E is the main literature benchmark level; it must score like any other."""
    r = dict(refs)
    r["E"] = {k(A), k(Bm), k(C)}
    s = score_query(AttemptStream("q", X, [C]), r, k=1)
    assert s.hit["E"] == 1
    assert s.recall["E"] == pytest.approx(1 / 3)


def test_missing_series_stays_unavailable_while_episode_scores(refs):
    """The corpus has no reviewed series, so S is None while E still reports a number.

    S must NOT be filled from E: they are distinct levels with distinct meanings.
    """
    r = {"D": refs["D"], "E": {k(A), k(Bm), k(C)}, "P": refs["P"]}
    s = score_query(AttemptStream("q", X, [C]), r, k=1)
    assert s.hit["S"] is None and s.recall["S"] is None
    assert s.hit["E"] == 1


def test_episode_only_hit_flags_incremental_recovery(refs):
    r = {"D": {k(A)}, "E": {k(A), k(C)}}
    s = score_query(AttemptStream("q", X, [C]), r, k=1)
    assert s.hit["D"] == 0 and s.hit["E"] == 1
    assert s.episode_only_hit is True


def test_episode_only_hit_is_none_when_a_level_is_unavailable(refs):
    r = {"E": {k(A), k(C)}}
    s = score_query(AttemptStream("q", X, [C]), r, k=1)
    assert s.episode_only_hit is None, "an unavailable level is not 'no hit there'"


def test_paper_increment_falls_back_to_episode_when_series_absent(refs):
    """With no verified series, the paper level's increment is measured over episode."""
    r = {"D": {k(A)}, "E": {k(A)}, "P": {k(A), k(C)}}
    s = score_query(AttemptStream("q", X, [C]), r, k=1)
    assert s.hit["E"] == 0 and s.hit["P"] == 1
    assert s.paper_only_hit is True


def test_paper_increment_uses_series_when_it_is_verified(refs):
    r = {"D": {k(A)}, "E": {k(A), k(C)}, "S": {k(A), k(C)}, "P": {k(A), k(C)}}
    s = score_query(AttemptStream("q", X, [C]), r, k=1)
    # series already got it, so paper adds nothing
    assert s.paper_only_hit is False
