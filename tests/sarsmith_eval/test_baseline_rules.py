"""The rule baselines' budget accounting and seed independence.

What is being guarded: these are the FLOOR the real methods are read against. A control that
quietly re-draws invalid attempts, or shares a stream between seeds, sets that floor too high and
makes every genuine method look worse than it is.
"""
from __future__ import annotations

import pytest

from src.covalentformer_eval.baselines.mine_transforms import mine
from src.covalentformer_eval.baselines.rules import (STATUS_INVALID, STATUS_NO_MATCH, STATUS_OK,
                                                     generate)
from src.covalentformer_eval.baselines.vocabulary import (Transform, TransformVocabulary,
                                                          VocabularyProvenance)

pytest.importorskip("rdkit")

PARENT = "Cc1ccc(N)cc1"


def _vocab():
    rows = [
        {"paper_id": "p1", "parent_smiles": "Cc1ccc(O)cc1", "product_smiles": "Clc1ccc(O)cc1"},
        {"paper_id": "p2", "parent_smiles": "Cc1ccc(F)cc1", "product_smiles": "Clc1ccc(F)cc1"},
        {"paper_id": "p3", "parent_smiles": "Cc1ccc(Br)cc1", "product_smiles": "Brc1ccc(Br)cc1"},
    ]
    return mine(rows, partition="provisional_development")


# ---------------------------------------------------------------------------
# Budget
# ---------------------------------------------------------------------------
def test_every_scheduled_attempt_is_emitted():
    """K scheduled means K rows, whatever happened in them."""
    att = generate(_vocab(), PARENT, query_id="q", method="random_edit", k=25)
    assert len(att) == 25
    assert [a.attempt_index for a in att] == list(range(25))


def test_a_parent_with_no_applicable_transform_still_spends_its_budget():
    v = TransformVocabulary(
        [Transform(before="[1*]S(=O)(=O)N", after="[1*]C(F)(F)F", n_papers=1)],
        VocabularyProvenance(partition="provisional_development"))
    att = generate(v, "CCO", query_id="q", method="random_edit", k=10)
    assert len(att) == 10
    assert all(a.status == STATUS_NO_MATCH for a in att)
    assert all(a.n_applicable_transforms == 0 for a in att)


def test_an_invalid_product_is_spent_not_retried():
    """A transform that cannot produce a valid molecule must consume its attempt."""
    v = TransformVocabulary(
        [Transform(before="[1*]C", after="[1*][Xe]([Xe])([Xe])([Xe])([Xe])[Xe]", n_papers=1)],
        VocabularyProvenance(partition="provisional_development"))
    att = generate(v, PARENT, query_id="q", method="random_edit", k=8)
    assert len(att) == 8, "an invalid draw must not be replaced by a fresh one"
    assert all(a.status in (STATUS_INVALID, STATUS_OK) for a in att)


def test_parent_copies_are_flagged_and_still_spend_budget():
    """A transform whose product is the parent is recorded as a copy, not dropped."""
    v = TransformVocabulary([Transform(before="[1*]C", after="[1*]C", n_papers=1)],
                            VocabularyProvenance(partition="provisional_development"))
    att = generate(v, PARENT, query_id="q", method="random_edit", k=5)
    assert len(att) == 5
    oks = [a for a in att if a.status == STATUS_OK]
    assert oks and all(a.is_parent_copy for a in oks)


def test_parent_copy_detection_is_structural_not_textual():
    """Two spellings of one molecule are one copy; a string compare would miss it."""
    from src.covalentformer_eval.baselines.rules import _same_molecule
    assert _same_molecule("C1=CC=CC=C1", "c1ccccc1")
    assert not _same_molecule("c1ccccc1", "Cc1ccccc1")


# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------
def test_the_same_seed_reproduces_exactly():
    v = _vocab()
    a = generate(v, PARENT, query_id="q", method="random_edit", seed=20261222, k=20)
    b = generate(v, PARENT, query_id="q", method="random_edit", seed=20261222, k=20)
    assert [x.product_smiles_raw for x in a] == [x.product_smiles_raw for x in b]


def test_different_seeds_do_not_share_a_stream():
    v = _vocab()
    a = generate(v, PARENT, query_id="q", method="random_edit", seed=1, k=40)
    b = generate(v, PARENT, query_id="q", method="random_edit", seed=2, k=40)
    assert [x.transform_after for x in a] != [x.transform_after for x in b], (
        "two seeds producing an identical sequence means they share a stream, which defeats "
        "running more than one"
    )


def test_different_queries_do_not_share_a_stream():
    v = _vocab()
    a = generate(v, PARENT, query_id="qA", method="random_edit", seed=7, k=30)
    b = generate(v, PARENT, query_id="qB", method="random_edit", seed=7, k=30)
    assert [x.transform_after for x in a] != [x.transform_after for x in b]


# ---------------------------------------------------------------------------
# The two priors differ only in weighting
# ---------------------------------------------------------------------------
def test_frequent_edit_favours_better_supported_transforms():
    """With support 2:1, the better-supported transform should dominate over many draws."""
    v = TransformVocabulary(
        [Transform(before="[1*]C", after="[1*]Cl", n_papers=20),
         Transform(before="[1*]C", after="[1*]Br", n_papers=1)],
        VocabularyProvenance(partition="provisional_development"))
    att = generate(v, PARENT, query_id="q", method="frequent_edit", seed=5, k=200)
    cl = sum(1 for a in att if a.transform_after == "[1*]Cl")
    br = sum(1 for a in att if a.transform_after == "[1*]Br")
    assert cl > br * 3, (cl, br)


def test_random_edit_does_not_favour_support():
    v = TransformVocabulary(
        [Transform(before="[1*]C", after="[1*]Cl", n_papers=20),
         Transform(before="[1*]C", after="[1*]Br", n_papers=1)],
        VocabularyProvenance(partition="provisional_development"))
    att = generate(v, PARENT, query_id="q", method="random_edit", seed=5, k=200)
    cl = sum(1 for a in att if a.transform_after == "[1*]Cl")
    br = sum(1 for a in att if a.transform_after == "[1*]Br")
    assert 0.5 < (cl / max(br, 1)) < 2.0, (cl, br)


def test_unknown_method_is_refused():
    with pytest.raises(ValueError, match="unknown rule method"):
        generate(_vocab(), PARENT, query_id="q", method="frequent_edit_v2", k=1)


def test_site_ambiguity_is_recorded():
    """"One transform, six sites" and "six transforms" are different and must not merge."""
    att = generate(_vocab(), PARENT, query_id="q", method="random_edit", k=10)
    scored = [a for a in att if a.status == STATUS_OK]
    assert scored
    assert all(a.n_sites_for_chosen >= 1 for a in scored)


# ---------------------------------------------------------------------------
# Product integrity
# ---------------------------------------------------------------------------
def test_products_never_contain_a_dummy_atom():
    """A substructure replacement once welded a dummy into the scaffold.

    "Nc1cc*(Cl)cc1" is VALID SMILES and sanitises cleanly, so validity and uniqueness both looked
    healthy while every molecule was chemically meaningless. Nothing carrying a dummy may score.
    """
    att = generate(_vocab(), PARENT, query_id="q", method="random_edit", k=30)
    for a in att:
        if a.status == STATUS_OK:
            assert "*" not in a.product_smiles_raw, a.product_smiles_raw


def test_the_scaffold_survives_the_edit():
    """The ring the transform hangs off must still be there afterwards."""
    from src.covalentformer_eval.baselines.rules import _apply
    smi, reason = _apply("Cc1ccc(N)cc1", "[1*]C", "[1*]Cl", 0)
    assert smi == "Nc1ccc(Cl)cc1", (smi, reason)


def test_an_identity_transform_reproduces_the_parent_exactly():
    from src.covalentformer_eval.baselines.rules import _apply
    smi, _ = _apply("Cc1ccc(N)cc1", "[1*]C", "[1*]C", 0)
    assert smi == "Cc1ccc(N)cc1"


def test_an_edit_that_consumes_the_molecule_is_rejected():
    """The attachment wildcard can match the fragment side and delete the whole scaffold.

    A 20-heavy-atom parent came back as nitromethane, and "[1*]O >> [1*]C" as ethane. Both are
    valid molecules that would have counted toward validity, uniqueness and diversity.
    """
    from src.covalentformer_eval.baselines.rules import _apply
    smi, reason = _apply("CC(=O)Nc1ccc(S(N)(=O)=O)cc1", "[1*]C", "[1*][N+](=O)[O-]", 0)
    if smi is not None:
        from rdkit import Chem
        assert Chem.MolFromSmiles(smi).GetNumHeavyAtoms() >= 15, smi
    else:
        assert reason.startswith("atoms_not_conserved"), reason


def test_atom_conservation_accounting_is_right_for_a_good_edit():
    from src.covalentformer_eval.baselines.rules import _apply, _heavy
    parent = "Cc1ccc(N)cc1"
    smi, reason = _apply(parent, "[1*]C", "[1*]Cl", 0)
    assert smi is not None, reason
    assert _heavy(smi) == _heavy(parent)          # C -> Cl: one heavy atom for one


def test_fragment_heavy_count_excludes_the_dummy():
    from src.covalentformer_eval.baselines.rules import _frag_heavy
    assert _frag_heavy("[1*]C") == 1
    assert _frag_heavy("[1*]Cl") == 1
    assert _frag_heavy("[1*]c1ccccc1") == 6
