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

from sarsmith_eval.baselines import rules, vocabulary
from sarsmith_eval.baselines.vocabulary import (Transform, TransformVocabulary,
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


# =============================================================================================
# The multi-component (salt) application defect, fixed 2026-12-25.
#
# RunReactants returns only the component it matched, so a salted parent lost its counterion and
# the conservation gate -- which subtracted the fragment from the WHOLE parent -- rejected a
# correct edit as `atoms_not_conserved`. 198 of 420 residual attempts on the shipped rule
# streams, concentrated in 2 of 48 parents that each scored 0/50 on BOTH rule methods.
# =============================================================================================

def test_a_salted_parent_keeps_its_counterion_instead_of_being_rejected():
    from sarsmith_eval.baselines.rules import _apply
    smi, err = _apply("CCO.Cl", "[*]O", "[*]N", 0)
    assert err == "", f"a salt must not be rejected, got {err!r}"
    assert smi is not None
    parts = set(smi.split("."))
    assert "Cl" in parts, f"counterion dropped: {smi!r}"
    assert "CCN" in parts, f"edit not applied: {smi!r}"


def test_every_untouched_component_survives_not_merely_the_first():
    """Two counterions: a fix that reattached only one would pass the test above."""
    from sarsmith_eval.baselines.rules import _apply
    smi, err = _apply("CCO.[Na+].[Cl-]", "[*]O", "[*]N", 0)
    assert err == ""
    parts = sorted(smi.split("."))
    assert parts == sorted(["CCN", "[Na+]", "[Cl-]"]), parts


def test_the_fix_is_a_no_op_for_single_component_parents():
    """46 of the 48 scored parents are single-component. The fix must not touch them at all.

    Pinned as an equality against the pre-fix computation, not merely 'it still works': the
    risk of a multi-component branch is that it changes the common path by accident.
    """
    from sarsmith_eval.baselines.rules import _apply, _heavy, _frag_heavy
    for parent, before, after in (("CCO", "[*]O", "[*]N"),
                                  ("c1ccccc1O", "[*]O", "[*]N"),
                                  ("CCOCC", "[*]O", "[*]S")):
        smi, err = _apply(parent, before, after, 0)
        if err:
            continue
        assert "." not in smi, f"single-component parent gained a component: {smi!r}"
        # the conservation identity the original code asserted, restated here
        assert _heavy(smi) == _heavy(parent) - _frag_heavy(before) + _frag_heavy(after)


def test_the_collapse_gate_keeps_its_full_strength_inside_the_component():
    """The gate exists to catch a template that eats the molecule. It must still do that.

    If the fix had relaxed conservation to 'any component may shrink', this is the case that
    would have started passing and a baseline emitting ethane would score as diverse.
    """
    from sarsmith_eval.baselines.rules import _apply
    smi, err = _apply("COc1ccccc1CCO", "[*]O", "[*]C", 0)
    assert smi is None
    assert err.startswith("atoms_not_conserved:"), err


def test_a_collapse_inside_a_salted_parent_is_still_caught():
    """The combination: carrying components through must not smuggle a collapse past the gate."""
    from sarsmith_eval.baselines.rules import _apply
    smi, err = _apply("COc1ccccc1CCO.Cl", "[*]O", "[*]C", 0)
    assert smi is None, f"a collapse was reassembled into a plausible salt: {smi!r}"
    assert err.startswith("atoms_not_conserved:"), err


def test_an_unresolvable_multicomponent_scope_is_reported_not_guessed():
    """Nothing mapping back must be REPORTED, never reassembled into a plausible-looking salt.

    This calls the production helper with a product whose atoms carry no back-pointers, which is
    the state the branch exists for. The earlier version of this test recomputed the same
    arithmetic itself and so could not fail when the production code did.
    """
    from sarsmith_eval.baselines.rules import _react_scope
    from rdkit import Chem

    class _Atom:
        def HasProp(self, _): return False
        def GetProp(self, _): raise AssertionError("must not be reached")

    class _Chosen:
        def GetAtoms(self): return [_Atom(), _Atom()]

    mol = Chem.MolFromSmiles("CCO.Cl")
    scope, untouched, err = _react_scope(mol, _Chosen(), "CCO.Cl")
    assert scope is None and untouched == []
    assert err.startswith("multicomponent_scope_unresolved:0_components_touched_of_2"), err


def test_single_component_scope_resolution_is_exactly_the_old_behaviour():
    """The helper must return the parent untouched, so the caller's arithmetic is unchanged."""
    from sarsmith_eval.baselines.rules import _react_scope
    from rdkit import Chem
    scope, untouched, err = _react_scope(Chem.MolFromSmiles("CCO"), None, "CCO")
    assert (scope, untouched, err) == ("CCO", [], "")


# ---------------------------------------------------------------------------------------------
# The two cases in the ordered shared-component test set that no fixture covered: a CHARGED
# PARENT and a GENUINE MULTIPART STRUCTURE. The neutral coformer, the dihydrochloride and the
# exact parent are covered above and by the cascade tests.
#
# The governing constraint is "never infer source error from connectivity alone": a record with
# several components is not thereby a broken record, and these assert that nothing in the path
# treats it as one.
# ---------------------------------------------------------------------------------------------

def test_a_charged_parent_is_the_molecule_not_a_counterion():
    """A formal charge is not formulation. The drug itself can carry one.

    Bethanechol and bretylium are quaternary ammonium DRUGS: single fragment, permanently
    cationic. A charge-normalising lookup that forgets to ask whether the fragment is the whole
    record would call them formulation and leave nothing behind. Checked because the merged
    vocabulary normalises charge before lookup, which is right for matching chloride written as
    [Cl-] or Cl, and wrong the moment it is applied to a cation that IS the molecule.
    """
    from rdkit import Chem
    from sarsmith_eval.scoring.cascade import (_is_formulation_fragment,
                                                     _principal_fragment)
    # Asserted on the LOOKUP ITSELF. _principal_fragment returns early on a single fragment and
    # never reaches the vocabulary, so asserting only through it would pass even if the lookup
    # called a cationic drug a counterion -- a test that cannot see the thing it names.
    for smi in ("C[N+](C)(C)CC(C)OC(N)=O",            # bethanechol, cationic drug
                "CC[N+](C)(C)c1ccccc1CBr"):           # bretylium, cationic drug
        m = Chem.MolFromSmiles(smi)
        assert m is not None, smi
        assert _is_formulation_fragment(m) is False, smi
        frag, basis = _principal_fragment(m)
        assert basis == "sole_fragment", (smi, basis)
        assert Chem.MolToSmiles(frag) == Chem.MolToSmiles(m), smi

    # THE ASYMMETRY THAT MAKES THE EARLY RETURN LOAD-BEARING, measured rather than assumed:
    # acetate IS in the vocabulary, correctly, because it is a common counterion. So a caller
    # that applies this lookup WITHOUT first asking whether the fragment is the whole record
    # deletes a legitimate lone-acetate parent and leaves nothing. The guard is the single-
    # fragment early return in _principal_fragment, and this pins the behaviour it depends on.
    acetate = Chem.MolFromSmiles("CC(=O)[O-]")
    assert _is_formulation_fragment(acetate) is True, "vocabulary changed: acetate dropped"
    frag, basis = _principal_fragment(acetate)
    assert basis == "sole_fragment" and frag is not None, (basis, frag)
    assert Chem.MolToSmiles(frag) == Chem.MolToSmiles(acetate)

    # And the paired direction: a charged SPECIES that really is a counterion still matches when
    # it is one fragment of several, so normalising charge is not simply disabled.
    salt = Chem.MolFromSmiles("CCO.[Na+].[Cl-]")
    frag, basis = _principal_fragment(salt)
    assert Chem.MolToSmiles(frag) == "CCO", Chem.MolToSmiles(frag)
    assert basis == "sole_substantive_fragment", basis


def test_a_genuine_multipart_structure_announces_an_arbitrary_choice():
    """Two substantive components: the choice IS arbitrary and the basis must say so.

    This is the case the size proxy hides. A co-crystal of two real compounds, or a parent
    written as two enantiomer fragments, has no principal fragment -- and returning one silently,
    by size, is how the counterion defect was armed in the first place. The contract here is not
    that the function picks correctly; it is that it REPORTS that it could not.
    """
    from rdkit import Chem
    from sarsmith_eval.scoring.cascade import _principal_fragment
    cases = [
        # Two substantive drugs, different sizes: size would answer confidently and wrongly.
        ("CC(=O)Oc1ccccc1C(=O)O.CN1C=NC2=C1C(=O)N(C)C(=O)N2C", "largest_of_several_substantive"),
        # Equal-size enantiomer fragments: size breaks the tie by POSITION, which is no tie-break.
        ("C[C@H](N)C(=O)O.C[C@@H](N)C(=O)O", "largest_of_several_substantive"),
    ]
    for smi, want_basis in cases:
        m = Chem.MolFromSmiles(smi)
        assert m is not None, smi
        frag, basis = _principal_fragment(m)
        assert basis == want_basis, (smi, basis, want_basis)
        assert frag is not None, smi

    # The constraint in its own right: several components is NOT evidence of a bad record. The
    # rules path must still run on a multipart parent and conserve atoms over the edited
    # component only, which is what _react_scope exists to do.
    from sarsmith_eval.baselines.rules import _react_scope
    scope, untouched, err = _react_scope(Chem.MolFromSmiles("CCO"), Chem.MolFromSmiles("CCO"),
                                         "CCO")
    assert err == "" and untouched == [], (scope, untouched, err)


def test_the_vocabulary_is_pinned_by_content_because_provenance_cannot_see_a_content_change():
    """Ruling: pin the ARTIFACT, not the recipe.

    RDKit's MCS limit is wall-clock bounded, so the build is a function of machine load and
    cannot be made reproducible by seeding. Measured: two builds from byte-identical input gave
    mcs_timeout 147 vs 144 and identity_transform 28 vs 27 while the transform set held at 528.
    So consumers load a hashed artifact and verify it; they do not rebuild and hope.

    The defect this closes is NOT the nondeterminism. `provenance.fingerprint()` hashes the
    provenance dict -- counts and labels -- so it is a hash of the artifact's DESCRIPTION: it
    moves when nothing moved, and it does NOT move when every transform changes. This test
    asserts that second direction directly, because it is the one that matters and the one no
    amount of reading would reveal.
    """
    import json
    import os

    import pytest
    from sarsmith_eval.baselines import package_runs as P
    from sarsmith_eval.baselines.vocabulary import TransformVocabulary, VocabularyProvenance

    src = None
    for root in (P.REPO, os.getcwd()):
        c = os.path.join(root, "data", "baselines", "vocab_train_only_v3.json")
        if os.path.isfile(c):
            src = c
            break
    if src is None:
        pytest.skip("no pinned vocabulary in this tree")

    assert TransformVocabulary.from_json(src), "the pinned artifact must load"

    payload = json.load(open(src))
    assert payload.get("content_sha256"), "a shipped vocabulary must carry a content pin"

    # Edit one transform. Counts, labels and papers are untouched.
    payload["transforms"][0]["after"] = "[*:1]CCCCCCCC"

    # THE POINT: the provenance fingerprint still matches. It cannot see this.
    prov = VocabularyProvenance(**{k: v for k, v in payload["provenance"].items()
                                   if k != "is_frozen"})
    assert prov.fingerprint() == payload["fingerprint"], (
        "this test is built on the provenance hash being blind to a content edit; if it now "
        "detects one, the content pin may be redundant and this test should be revisited")

    # The content hash does see it.
    assert TransformVocabulary.content_sha256(payload["transforms"]) != payload["content_sha256"]

    tmp = os.path.join(os.path.dirname(src), "_tampered_probe.json")
    try:
        json.dump(payload, open(tmp, "w"))
        with pytest.raises(ValueError) as e:
            TransformVocabulary.from_json(tmp)
        assert "CONTENT mismatch" in str(e.value)

        # An artifact nothing checks must not read as a verified one.
        payload.pop("content_sha256")
        json.dump(payload, open(tmp, "w"))
        with pytest.raises(ValueError) as e2:
            TransformVocabulary.from_json(tmp)
        assert "no content_sha256" in str(e2.value)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def test_an_empty_prompt_is_REFUSED_not_reported_clean():
    """Every cleanliness loop iterates nothing on an empty prompt, so it reports clean.

    A prompt is at minimum the parent SMILES; empty means construction failed upstream. The model
    would then generate from nothing, score 0, and the zero would read as a model result rather
    than a harness fault -- the same way a bare reference string scored a perfect match as 0.0.
    """
    import pytest

    from sarsmith_eval.baselines.lm.prompts import LeakageRefusal, assert_prompt_clean

    for empty in ("", "   ", "\n\t "):
        with pytest.raises(LeakageRefusal) as exc:
            assert_prompt_clean(empty, ["SECRET"])
        assert "EMPTY" in str(exc.value)

    # and it must still do its actual job
    assert_prompt_clean("Parent: CCO\nObjective: improve potency", ["SECRET"])
    with pytest.raises(LeakageRefusal):
        assert_prompt_clean("Parent: CCO SECRET", ["SECRET"])

def test_the_reachability_rule_holds_for_the_gates_that_ship_a_stream():
    """Each instrument on the scoring path must have a failing branch reachable from empty input.

    Stated as a property rather than a list, so it keeps meaning as gates are added: the merged
    form of the probe rule and the gate rule is that the instrument must be ABLE TO FAIL on the
    data it is handed. A control that cannot come out differently, a gate that cannot refuse, and
    a check with nothing to check are the same object.
    """
    import pytest

    from sarsmith_eval.baselines.join_gate import (
        BackendNotOperationalError, ReferenceJoinError, assert_backend_operational,
        assert_join_is_sound)

    with pytest.raises(BackendNotOperationalError):
        assert_backend_operational([], label="empty")
    with pytest.raises(ReferenceJoinError):
        assert_join_is_sound([], [], 0, label="empty")
    with pytest.raises(ReferenceJoinError):
        assert_join_is_sound([{"product_key": "A", "query_id": "q"}], [], 0, label="no-refs")



def test_queries_provenance_handles_both_shapes_instead_of_crashing_after_generation():
    """--queries arrives as an export dict OR as a delivered panel's bare LIST.

    The list shape raised AttributeError on payload.get() AFTER a complete 2,300-attempt
    generation, destroying the run record for work that had already succeeded. The attempts
    survived only because they are written incrementally. A provenance field must never be
    able to discard a finished run, and an absent manifest must read as an absent manifest.
    """
    import importlib.util, os
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(repo, "experiments", "covalentformer", "v9_3_1",
                        "run_end_to_end_drugassist.py")
    spec = importlib.util.spec_from_file_location("_da_runner", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # the shape that crashed
    out = mod._queries_provenance([{"inputs": {}}, {"inputs": {}}])
    assert out["queries_source_manifest"] is None
    assert out["queries_source_manifest_sha256"] is None
    assert "bare list of 2 records" in out["queries_source_basis"], out["queries_source_basis"]

    # the shape that worked
    out = mod._queries_provenance({"source_manifest": "m.json", "source_manifest_sha256": "ab"})
    assert out["queries_source_manifest"] == "m.json"
    assert out["queries_source_manifest_sha256"] == "ab"

    # and neither shape may raise, which is the whole point
    for payload in ([], {}, [{"a": 1}], {"source_manifest": None}):
        got = mod._queries_provenance(payload)
        assert "queries_source_basis" in got


def test_mode_is_checked_against_the_prompts_not_asserted():
    """goal_blind and mode were hardcoded True/"A" and not conditioned on anything.

    For a mode-B run both are factually wrong, and the consequence is not cosmetic:
    sequence_based.py gates on `goal_blind and mode in (Mode.B, Mode.C)` and composes the
    scored id as `<method>+goal_blind`, filing a model that was handed the objective verbatim
    as a goal-BLIND baseline. That turns "a model that received the objective still scored
    0/46, below the echo-the-input null" into "a goal-blind baseline scored 0/46" -- a weaker
    claim, and the one nobody re-examines.

    The attempt rows carry NO mode field, so the declaration is checked against the evidence
    that is in them: whether the rendered prompts carry the goal line.
    """
    import importlib.util, os, pytest
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(repo, "experiments", "covalentformer", "v9_3_1",
                        "run_end_to_end_drugassist.py")
    spec = importlib.util.spec_from_file_location("_da_mode", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    goal = [{"prompt": "Design goal: do the thing\nPropose one."} for _ in range(10)]
    bare = [{"prompt": "Propose one."} for _ in range(10)]

    out = mod._mode_checked_against_prompts("B", goal)
    assert out["mode"] == "B" and out["goal_blind"] is False
    assert "10 of 10" in out["mode_basis"]

    out = mod._mode_checked_against_prompts("A", bare)
    assert out["mode"] == "A" and out["goal_blind"] is True

    # both contradictions must REFUSE, not be recorded
    with pytest.raises(SystemExit) as e:
        mod._mode_checked_against_prompts("A", goal)
    assert "must not contain the objective" in str(e.value)
    with pytest.raises(SystemExit) as e:
        mod._mode_checked_against_prompts("B", bare)
    assert "unsupportable" in str(e.value)

    # a partially-goal-conditioned stream is not quietly accepted as B
    with pytest.raises(SystemExit):
        mod._mode_checked_against_prompts("B", goal[:5] + bare[:5])


def _stage_arm(run_root, arm="m1", ck="ck_step_000010", kind=None, trainer_state=False):
    import os, json
    d = os.path.join(run_root, arm)
    c = os.path.join(d, ck)
    os.makedirs(c, exist_ok=True)
    with open(os.path.join(d, "resolved_config.json"), "w") as fh:
        fh.write("{}")
    if kind is not None:
        with open(os.path.join(c, "CHECKPOINT_KIND.json"), "w") as fh:
            json.dump(kind, fh)
    if trainer_state:
        with open(os.path.join(c, "trainer_state.pt"), "wb") as fh:
            fh.write(b"x" * 64)
    return c


def test_training_arms_refuses_a_declaration_its_contents_contradict(tmp_path):
    """The collector deliberately does not 'correct' CHECKPOINT_KIND.json from the disk.

    That is the right call -- correcting it would destroy the disagreement -- which makes
    asserting the declaration against the contents the CALLER's job. A checkpoint declaring
    resumable=true with no trainer_state.pt is a claim that is discovered on a failed resume
    months later, which is the most expensive moment to discover it.
    """
    import pytest
    from sarsmith_eval.baselines.package_runs import _training_arms, PackagingError

    rr = str(tmp_path / "runs"); stage = str(tmp_path / "stage")
    import os; os.makedirs(stage, exist_ok=True)

    _stage_arm(rr, kind={"kind": "resume", "resumable": True}, trainer_state=False)
    with pytest.raises(PackagingError) as e:
        _training_arms(rr, stage)
    assert "no trainer_state.pt" in str(e.value)

    # and the opposite direction: declared non-resumable while carrying resume state
    rr2 = str(tmp_path / "runs2")
    _stage_arm(rr2, kind={"kind": "generation", "resumable": False}, trainer_state=True)
    with pytest.raises(PackagingError) as e:
        _training_arms(rr2, stage)
    assert "declares resumable=false" in str(e.value)


def test_training_arms_records_undeclared_instead_of_guessing(tmp_path):
    """UNDECLARED is not resumable=false. The first says nobody wrote it down; the second is a
    statement about the checkpoint. 11 directories predate the declaration, so dropping them
    would hide them and defaulting them would assert something nobody checked."""
    import os, json
    from sarsmith_eval.baselines.package_runs import _training_arms

    rr = str(tmp_path / "runs"); stage = str(tmp_path / "stage")
    os.makedirs(stage, exist_ok=True)
    _stage_arm(rr, kind=None)

    j, md = _training_arms(rr, stage)
    rec = json.load(open(os.path.join(stage, j)))
    assert rec["_undeclared_checkpoints"] == ["m1/ck_step_000010"]
    assert rec["arms"]["m1"]["checkpoints"][0]["kind"] == "UNDECLARED"
    assert rec["_checkpoint_bytes_shipped"] is False
    assert "UNDECLARED" in open(os.path.join(stage, md)).read()


def test_training_arms_refuses_a_run_root_that_does_not_exist(tmp_path):
    """Collecting from a missing path returns no arms, which reads as 'no training arms ran'."""
    import pytest
    from sarsmith_eval.baselines.package_runs import _training_arms, PackagingError
    with pytest.raises((PackagingError, ValueError)) as e:
        _training_arms(str(tmp_path / "nope"), str(tmp_path))
    assert "not a directory" in str(e.value) or "cannot import" in str(e.value)


def test_attribution_separates_the_product_from_the_reasoning():
    """A permissive tier can credit a molecule the model named while reasoning.

    tier3 refuses `ambiguous_multiple_candidates`, so it never CHOOSES between a product and an
    incidental mention. The case that survives that guard is truncation: when a completion ends
    before its product block, the only parseable molecule can be one named in the hypothesis
    prose, and tier3 accepts it as the sole candidate with nothing wrong from its point of view.
    Measured on M0-HSY, that is 1 of 11 reference hits.
    """
    from sarsmith_eval.scoring.attribution import locate, attribute, hits_by_attribution

    prod = "<hypothesis>we considered CC(=O)O</hypothesis><product>CCO</product>"
    assert locate(prod, "CCO") == "product"
    assert locate(prod, "CC(=O)O") == "hypothesis"

    # truncated before the product block: the only molecule is from the reasoning
    trunc = "<hypothesis>a close analogue is CCO and it should"
    assert locate(trunc, "CCO") == "hypothesis"

    # a closing tag closes it: text between blocks belongs to neither
    between = "<hypothesis>x</hypothesis> CCO <product>CC</product>"
    assert locate(between, "CCO") == "before_any_tag"

    # unlocatable is None, never defaulted to an answer or to reasoning
    assert locate("no molecule here", "CCO") is None
    assert attribute([("no molecule here", "CCO")])["unlocatable"] == 1

    # the per-query split reports BOTH numbers so the correction's size stays visible
    recs = [{"query_id": "q1", "raw_text": prod, "smiles_raw": "CCO"},
            {"query_id": "q2", "raw_text": trunc, "smiles_raw": "CCO"}]
    out = hits_by_attribution(recs, {"q1": {"CCO"}, "q2": {"CCO"}})
    assert out["hit_queries_any_block"] == 2
    assert out["hit_queries_product_block"] == 1
    assert out["hit_queries_only_from_reasoning"] == ["q2"]


def test_an_all_empty_arm_is_refused_by_a_paired_test_but_charged_in_the_mean():
    """The case the previous code read as a landslide.

    Measured on the real panel: M0-Y frozen produced ZERO molecules on 46 of 46 queries under
    the contract policy, and a Wilcoxon over MaxTanResult.value returned 0/46 at p<0.0001 --
    an empty stream given the authority of a significance test.

    The fix is NOT to return None for an empty stream. This module's docstring records that an
    earlier implementation did exactly that and it "silently dropped generation failures out of
    the denominator and flattered any method that produced nothing". Both requirements hold at
    once: the macro MEAN charges silence as 0.0, and a PAIRED TEST refuses to read it as a
    measurement of dissimilarity.
    """
    from sarsmith_eval.scoring.maxtan import (MaxTanResult, aggregate_maxtan,
                                              paired_measured)

    good = [MaxTanResult(query_id=f"q{i}", k=50, value=0.8) for i in range(4)]
    empty = [MaxTanResult(query_id=f"q{i}", k=50, value=0.0, failure=True) for i in range(4)]

    # the MEAN still charges an arm that produced nothing -- it does not get to opt out
    agg = aggregate_maxtan(empty)
    assert agg["n_scored"] == 4, "a failure must stay in the denominator of the mean"

    # the PAIRED TEST refuses every pair and says so, instead of returning a 4-0 landslide
    out = paired_measured(good, empty)
    assert out["n_paired"] == 0
    assert out["n_common_queries"] == 4
    assert out["excluded_b_produced_nothing"] == 4
    assert out["a_values"] == [] and out["b_values"] == []

    # and a genuinely measured pair is not dropped
    out2 = paired_measured(good, [MaxTanResult(query_id=f"q{i}", k=50, value=0.5)
                                  for i in range(4)])
    assert out2["n_paired"] == 4
    assert out2["excluded_b_produced_nothing"] == 0
