"""Invariants the two rule baselines must not lose again.

Each test here corresponds to a defect that was actually present and that did NOT announce itself:
every one of them produced plausible-looking output. The vocabulary round-trip silently disarmed
every attachment constraint; eligibility and execution were built from two copies of one
substitution and drifted; and site selection filtered invalid products before drawing, so an
attempt that should have been spent came back carrying someone else's valid molecule.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from covalentformer_eval.baselines import rules, vocabulary
from covalentformer_eval.baselines.vocabulary import (Transform, TransformVocabulary,
                                                     VocabularyProvenance, query_pattern,
                                                     reaction_pattern)

TOLUENE = "Cc1ccccc1"
ANISOLE = "COc1ccccc1"


def _prov(**kw) -> VocabularyProvenance:
    kw.setdefault("partition", "unit_test")
    return VocabularyProvenance(**kw)


def _vocab(transforms) -> TransformVocabulary:
    return TransformVocabulary(transforms, _prov(n_transforms=len(transforms)))


# --------------------------------------------------------------------------------------------
# The eligibility/execution invariant
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("frag,attach", [
    ("[*]C", "c"), ("[*]Cl", "c"), ("[1*]OC", "c"), ("[*:1]N", "C"),
    ("[*]C(F)(F)F", "c"), ("[*]c1ccccc1", "C"), ("[*]O", "*"),
])
def test_eligibility_and_reaction_are_one_template(frag, attach):
    """The query that decides eligibility and the template that fires differ only by the atom map.

    Pinned because they used to be built by two near-identical routines, one of which substituted
    only the FIRST attachment spelling. A transform was then declared eligible on the strength of a
    pattern that was not the pattern the reaction used.
    """
    q = query_pattern(frag, attach)
    r = reaction_pattern(frag, attach)
    assert r.replace(":1]", "]") == q
    assert "*" not in q.replace("[*]", "") or attach == "*"


def test_no_dummy_spelling_survives_substitution():
    """Every accepted spelling is substituted, not just the canonical one."""
    for frag in ("[*]C", "[1*]C", "[*:1]C"):
        assert "*" not in query_pattern(frag, "c")
        assert "*" not in reaction_pattern(frag, "c")


def test_applicable_implies_the_reaction_can_fire():
    """A transform reported applicable must produce at least one product.

    This is the invariant the brief asks to be verified: eligibility is decided by the same
    structural check the reaction performs, so `no_product` cannot be the outcome of a draw taken
    from the applicable set. If this fails, every applicable-but-unfireable transform is a wasted
    attempt charged to the baseline.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    ts = [Transform(before="[*]C", after="[*]Cl", attach="c", n_papers=3),
          Transform(before="[*]OC", after="[*]F", attach="c", n_papers=2),
          Transform(before="[*]Br", after="[*]I", attach="c", n_papers=1)]
    vocab = _vocab(ts)
    for parent in (TOLUENE, ANISOLE):
        mol = Chem.MolFromSmiles(parent)
        for _, t, n_sites in vocab.applicable(parent):
            assert n_sites > 0
            rxn = AllChem.ReactionFromSmarts(
                f"{reaction_pattern(t.before, t.attach)}>>{reaction_pattern(t.after, t.attach)}")
            assert rxn is not None
            assert rxn.RunReactants((mol,)), (
                f"{t.key} was reported applicable to {parent} but the reaction produced nothing")


def test_applicable_sites_returns_the_same_count_as_applicable():
    ts = [Transform(before="[*]C", after="[*]Cl", attach="c", n_papers=1)]
    vocab = _vocab(ts)
    counts = {t.key: n for _, t, n in vocab.applicable(TOLUENE)}
    sites = {t.key: len(m) for _, t, m in vocab.applicable_sites(TOLUENE)}
    assert counts == sites


# --------------------------------------------------------------------------------------------
# Serialisation: the defect behind the no-match rate
# --------------------------------------------------------------------------------------------

def test_attach_survives_a_json_round_trip(tmp_path):
    """`attach` must be written and read back.

    It used to be written by neither. Every vocabulary loaded from disk therefore had its
    attachment constraints reset to the bare wildcard, which lets the reaction template match with
    the mapped atom on the FRAGMENT side and carry the scaffold away -- counted as the baseline's
    failure rather than as our lost metadata.
    """
    ts = [Transform(before="[*]C", after="[*]Cl", attach="c", n_papers=2, n_pairs=5,
                    papers=frozenset({"doc_1", "doc_2"})),
          Transform(before="[*]N", after="[*]O", attach="C", n_papers=1, n_pairs=1,
                    papers=frozenset({"doc_3"}))]
    path = str(tmp_path / "v.json")
    _vocab(ts).to_json(path)
    back = TransformVocabulary.from_json(path)
    assert [t.attach for t in back] == ["c", "C"]
    assert [t.n_papers for t in back] == [2, 1]


def test_a_vocabulary_written_without_attach_is_refused(tmp_path):
    """Loading a pre-fix vocabulary must fail loudly, not default to the wildcard."""
    ts = [Transform(before="[*]C", after="[*]Cl", attach="c", n_papers=2)]
    path = str(tmp_path / "legacy.json")
    _vocab(ts).to_json(path)
    payload = json.load(open(path))
    for d in payload["transforms"]:
        d.pop("attach")
    json.dump(payload, open(path, "w"))
    with pytest.raises(ValueError, match="did not serialise `attach`"):
        TransformVocabulary.from_json(path)


def test_round_tripped_vocabulary_has_the_same_applicability(tmp_path):
    """The end-to-end consequence, measured rather than argued.

    A vocabulary that loses `attach` does not merely differ in a field: it reports different
    applicability and spends attempts differently. Comparing the two directly is what makes the
    defect a number rather than a story.
    """
    ts = [Transform(before="[*]C", after="[*]Cl", attach="c", n_papers=1),
          Transform(before="[*]OC", after="[*]N", attach="c", n_papers=1)]
    path = str(tmp_path / "v.json")
    _vocab(ts).to_json(path)
    back = TransformVocabulary.from_json(path)
    for parent in (TOLUENE, ANISOLE):
        before = [(t.key, n) for _, t, n in _vocab(ts).applicable(parent)]
        after = [(t.key, n) for _, t, n in back.applicable(parent)]
        assert before == after


# --------------------------------------------------------------------------------------------
# Sampling distributions over the applicable subset
# --------------------------------------------------------------------------------------------

def _drawn(parent, method, k=400, seed=7):
    ts = [Transform(before="[*]C", after="[*]Cl", attach="c", n_papers=1),
          Transform(before="[*]C", after="[*]F", attach="c", n_papers=9),
          # Inapplicable to toluene: no bromine anywhere.
          Transform(before="[*]Br", after="[*]I", attach="c", n_papers=50)]
    att = rules.generate(_vocab(ts), parent, query_id="q", method=method, k=k, seed=seed)
    from collections import Counter
    return att, Counter((a.transform_before, a.transform_after) for a in att)


def test_an_inapplicable_transform_is_never_drawn():
    """Even with 50x the paper support, a transform with no compatible site must not be sampled."""
    for method in ("random_edit", "frequent_edit"):
        _, drawn = _drawn(TOLUENE, method)
        assert ("[*]Br", "[*]I") not in drawn, method


def test_random_edit_stays_uniform_over_the_applicable_subset():
    """Restricting to applicable transforms must not reweight what is left."""
    _, drawn = _drawn(TOLUENE, "random_edit", k=600)
    a, b = drawn[("[*]C", "[*]Cl")], drawn[("[*]C", "[*]F")]
    assert a + b == 600
    assert abs(a - b) < 90, f"uniform draw looks skewed: {a} vs {b}"


def test_frequent_edit_stays_paper_weighted_over_the_applicable_subset():
    """1:9 paper support must survive the restriction as 1:9, renormalised over the subset only."""
    _, drawn = _drawn(TOLUENE, "frequent_edit", k=600)
    a, b = drawn[("[*]C", "[*]Cl")], drawn[("[*]C", "[*]F")]
    assert a + b == 600
    assert 0.04 < a / 600 < 0.16, f"expected ~0.10 for the 1-paper transform, got {a / 600:.3f}"


def test_the_two_methods_differ_only_in_the_prior():
    """Same applicable set, different mix. If they agreed, the comparison would say nothing."""
    _, r = _drawn(TOLUENE, "random_edit", k=600)
    _, f = _drawn(TOLUENE, "frequent_edit", k=600)
    assert r[("[*]C", "[*]Cl")] > f[("[*]C", "[*]Cl")]


# --------------------------------------------------------------------------------------------
# Attempt accounting
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 5, 20])
def test_every_scheduled_attempt_is_emitted(k):
    att, _ = _drawn(TOLUENE, "random_edit", k=k)
    assert len(att) == k
    assert [a.attempt_index for a in att] == list(range(k))


def test_a_parent_with_no_applicable_transform_still_spends_its_attempts():
    ts = [Transform(before="[*]Br", after="[*]I", attach="c", n_papers=1)]
    att = rules.generate(_vocab(ts), TOLUENE, query_id="q", method="random_edit", k=12)
    assert len(att) == 12
    assert all(a.status == rules.STATUS_NO_MATCH for a in att)
    assert all(a.n_applicable_transforms == 0 for a in att)


def test_invalid_chemistry_consumes_an_attempt_and_is_not_redrawn(monkeypatch):
    """The accounting contract, pinned independently of any particular bad reaction.

    Forcing every application to fail must produce exactly K attempts, all marked, with no
    substitute molecule smuggled in from another draw.
    """
    monkeypatch.setattr(rules, "_apply", lambda *a, **k: (None, "product_invalid:ValenceError"))
    ts = [Transform(before="[*]C", after="[*]Cl", attach="c", n_papers=1)]
    att = rules.generate(_vocab(ts), TOLUENE, query_id="q", method="random_edit", k=15)
    assert len(att) == 15
    assert all(a.status == rules.STATUS_INVALID for a in att)
    assert all(a.product_smiles_raw == "" for a in att)
    # The applicable count is still reported: an invalid product is not an inapplicable transform.
    assert all(a.n_applicable_transforms == 1 for a in att)


def test_site_selection_does_not_filter_before_drawing(monkeypatch):
    """A site whose product is unusable must be ABLE to be drawn.

    `_apply` used to sanitise all products, drop the failures and index into the survivors, so an
    unusable site was unreachable and its draw silently landed elsewhere. With K draws over a
    molecule that has several sites, at least one outcome must be able to come back failed; the
    guarantee tested here is the weaker, checkable one -- that the raw product list is indexed
    without being filtered first.
    """
    seen = {}
    real = rules._apply

    def spy(parent, before, after, site_index, attach="*"):
        seen.setdefault("indices", set()).add(site_index)
        return real(parent, before, after, site_index, attach)

    monkeypatch.setattr(rules, "_apply", spy)
    # Xylene: two methyls, so the ([*]C -> [*]Cl) transform has two distinct sites.
    ts = [Transform(before="[*]C", after="[*]Cl", attach="c", n_papers=1)]
    att = rules.generate(_vocab(ts), "Cc1ccccc1C", query_id="q", method="random_edit", k=40)
    assert len(att) == 40
    assert len(seen["indices"]) > 1, "site draws never varied; selection is not over sites"


def test_identical_seeds_reproduce_and_different_seeds_do_not_share_a_stream():
    a = rules.generate(_vocab([Transform(before="[*]C", after="[*]Cl", attach="c", n_papers=1),
                               Transform(before="[*]C", after="[*]F", attach="c", n_papers=1)]),
                       TOLUENE, query_id="q", method="random_edit", k=30, seed=1)
    b = rules.generate(_vocab([Transform(before="[*]C", after="[*]Cl", attach="c", n_papers=1),
                               Transform(before="[*]C", after="[*]F", attach="c", n_papers=1)]),
                       TOLUENE, query_id="q", method="random_edit", k=30, seed=1)
    c = rules.generate(_vocab([Transform(before="[*]C", after="[*]Cl", attach="c", n_papers=1),
                               Transform(before="[*]C", after="[*]F", attach="c", n_papers=1)]),
                       TOLUENE, query_id="q", method="random_edit", k=30, seed=2)
    assert [x.product_smiles_raw for x in a] == [x.product_smiles_raw for x in b]
    assert [x.transform_after for x in a] != [x.transform_after for x in c]


def test_a_product_carrying_a_dummy_never_scores():
    """A dummy atom in the product means the mapping failed; such a string must not be returned."""
    ts = [Transform(before="[*]C", after="[*]Cl", attach="c", n_papers=1)]
    att = rules.generate(_vocab(ts), TOLUENE, query_id="q", method="random_edit", k=10)
    for a in att:
        assert "*" not in a.product_smiles_raw


def test_weights_by_paper_support_refuses_an_unsupported_transform():
    ts = [Transform(before="[*]C", after="[*]Cl", attach="c", n_papers=0)]
    with pytest.raises(ValueError, match="no paper support"):
        _vocab(ts).weights_by_paper_support()


# --------------------------------------------------------------------------------------------
# no_match accounting: two different facts wearing one status
#
# THE DEFECT THESE PIN. `run_rule_baseline_yield.py` incremented one `zero_applicable` counter
# inside its `for cond in ("random_edit", "frequent_edit")` loop and published the total as
# `parents_with_zero_applicable`. A parent the vocabulary cannot touch is counted once per
# METHOD, so the shipped full-build artifact reports 2 uncovered parents where the data holds
# ONE, and the reduced artifact reports 4 where it holds TWO. The number was doubled and then
# read against a denominator of parents.
#
# Separating the two is not cosmetic: `inconsistent` is OUR defect and `uncovered` is the
# vocabulary's coverage, and the whole verdict of RULE_BASELINE_YIELD_FINDINGS.md turns on
# which of them the residual belongs to.
# --------------------------------------------------------------------------------------------

def _uncovered_vocab() -> TransformVocabulary:
    """A vocabulary with nothing that can touch toluene."""
    return _vocab([Transform(before="[1*]F", after="[1*]Br", attach="*", n_papers=1, n_pairs=1,
                             papers=("p1",))])


def test_an_uncovered_attempt_is_labelled_uncovered_not_merely_no_match():
    out = rules.generate(_uncovered_vocab(), "CCCCCCCC", query_id="q", method="random_edit", k=4)
    assert all(x.status == rules.STATUS_NO_MATCH for x in out)
    assert all(x.no_match_kind == rules.NO_MATCH_UNCOVERED for x in out), \
        [x.no_match_kind for x in out]


def test_an_inconsistent_attempt_is_labelled_inconsistent(monkeypatch):
    """Eligibility said yes and execution disagreed. That is ours, not the vocabulary's."""
    v = _vocab([Transform(before="[1*]C", after="[1*]Cl", attach="*", n_papers=1, n_pairs=1,
                          papers=("p1",))])
    monkeypatch.setattr(rules, "_apply", lambda *a, **k: (None, "atoms_not_conserved:x"))
    out = rules.generate(v, TOLUENE, query_id="q", method="random_edit", k=3)
    assert all(x.status == rules.STATUS_NO_MATCH for x in out)
    assert all(x.no_match_kind == rules.NO_MATCH_INCONSISTENT for x in out), \
        [x.no_match_kind for x in out]


def test_a_scoring_attempt_carries_no_no_match_kind():
    v = _vocab([Transform(before="[1*]C", after="[1*]Cl", attach="*", n_papers=1, n_pairs=1,
                          papers=("p1",))])
    out = rules.generate(v, TOLUENE, query_id="q", method="random_edit", k=4)
    assert all(x.no_match_kind == "" for x in out if x.status == rules.STATUS_OK)


def test_accounting_counts_parents_by_parent_and_attempts_by_attempt():
    """THE REGRESSION GUARD for the doubled parent count.

    One uncovered parent run under two methods must report ONE uncovered parent and TWO
    method rows -- never two parents.
    """
    v = _uncovered_vocab()
    attempts = []
    for method in ("random_edit", "frequent_edit"):
        attempts += rules.generate(v, "CCCCCCCC", query_id="p1", method=method, k=20)

    acc = rules.account_attempts(attempts)
    assert acc.n_parents == 1, "a parent run under two methods is still one parent"
    assert acc.n_method_rows == 2
    assert acc.n_methods == 2
    assert acc.n_attempts == 40
    assert acc.uncovered_parents == 1
    assert acc.uncovered_attempts == 40
    assert acc.inconsistent_attempts == 0
    assert acc.no_match_attempts == 40


def test_accounting_never_divides_a_parent_count_by_an_attempt_denominator():
    """Every published number must carry the unit it counts and the denominator it is over."""
    v = _uncovered_vocab()
    attempts = []
    for method in ("random_edit", "frequent_edit"):
        attempts += rules.generate(v, "CCCCCCCC", query_id="p1", method=method, k=20)
    d = rules.account_attempts(attempts).as_dict()

    for name, rec in d["counts"].items():
        assert rec["unit"] in ("attempts", "parents", "method_rows"), (name, rec)
        assert "denominator" in rec and "denominator_unit" in rec, (name, rec)
        assert rec["denominator_unit"] == rec["unit"], \
            f"{name} counts {rec['unit']} against a denominator of {rec['denominator_unit']}"

    assert d["counts"]["uncovered_parents"]["value"] == 1
    assert d["counts"]["uncovered_parents"]["denominator"] == 1
    assert d["counts"]["uncovered_attempts"]["value"] == 40
    assert d["counts"]["uncovered_attempts"]["denominator"] == 40


def test_accounting_separates_the_two_no_match_kinds(monkeypatch):
    """A mixed population: the two kinds must not be summed into one opaque total."""
    covered = _vocab([Transform(before="[1*]C", after="[1*]Cl", attach="*", n_papers=1,
                                n_pairs=1, papers=("p1",))])
    monkeypatch.setattr(rules, "_apply", lambda *a, **k: (None, "atoms_not_conserved:x"))
    attempts = rules.generate(covered, TOLUENE, query_id="covered", method="random_edit", k=5)
    attempts += rules.generate(_uncovered_vocab(), "CCCCCCCC", query_id="bare",
                               method="random_edit", k=7)

    acc = rules.account_attempts(attempts)
    assert acc.inconsistent_attempts == 5
    assert acc.uncovered_attempts == 7
    assert acc.no_match_attempts == 12
    assert acc.n_parents == 2
    assert acc.uncovered_parents == 1, "the parent WITH applicable transforms is not uncovered"


def test_accounting_uses_the_parent_key_it_is_given_not_a_truncated_smiles():
    """The yield script keyed parents on `smiles[:24]`. Two parents sharing a prefix would
    silently merge into one, so the accounting takes the key rather than inventing it."""
    v = _uncovered_vocab()
    # Two DIFFERENT parents whose 24-character prefixes collide, exactly as the yield script
    # would have keyed them.
    long_a, long_b = "CCCCCCCCCCCCCCCCCCCCCCCCO", "CCCCCCCCCCCCCCCCCCCCCCCCN"
    assert long_a[:24] == long_b[:24] and long_a != long_b
    a = rules.generate(v, long_a, query_id=long_a[:24], method="random_edit",
                       condition="parent_a", k=2)
    b = rules.generate(v, long_b, query_id=long_b[:24], method="random_edit",
                       condition="parent_b", k=2)

    merged = rules.account_attempts(a + b)
    assert merged.n_parents == 1, "a truncated key silently merges two parents into one"
    assert merged.uncovered_parents == 1

    # Given a key that actually distinguishes them, the same attempts are two parents.
    split = rules.account_attempts(a + b, parent_key=lambda x: x.condition)
    assert split.n_parents == 2
    assert split.uncovered_parents == 2
    assert split.uncovered_attempts == merged.uncovered_attempts == 4, \
        "the ATTEMPT count is unaffected by the parent key; only the parent count moves"
