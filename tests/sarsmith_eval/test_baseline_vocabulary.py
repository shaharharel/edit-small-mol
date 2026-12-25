"""The rule baselines' vocabulary: provenance, weighting and what it refuses to learn.

These guard the three properties that decide whether a "random" baseline is honest rather than
quietly informed: it is train-only, its frequency prior counts papers not pairs, and it cannot
learn a transform large enough to be a scaffold hop.
"""
from __future__ import annotations

import json
import os
import tempfile

import pytest

from src.covalentformer_eval.baselines.mine_transforms import mine
from src.covalentformer_eval.baselines.vocabulary import (MAX_FRAGMENT_HEAVY_ATOMS, Transform,
                                                          TransformVocabulary,
                                                          VocabularyProvenance)

pytest.importorskip("rdkit")


def _rows():
    # Three papers apply a methyl->CF3-ish change; one paper applies it many times.
    return [
        {"paper_id": "p1", "parent_smiles": "Cc1ccccc1", "product_smiles": "FC(F)(F)c1ccccc1"},
        {"paper_id": "p2", "parent_smiles": "Cc1ccc(N)cc1", "product_smiles": "FC(F)(F)c1ccc(N)cc1"},
        {"paper_id": "p3", "parent_smiles": "Cc1ccc(O)cc1", "product_smiles": "Clc1ccc(O)cc1"},
        {"paper_id": "p3", "parent_smiles": "Cc1ccc(F)cc1", "product_smiles": "Clc1ccc(F)cc1"},
        {"paper_id": "p3", "parent_smiles": "Cc1ccc(Br)cc1", "product_smiles": "Clc1ccc(Br)cc1"},
    ]


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------
def test_vocabulary_records_which_partition_built_it():
    v = mine(_rows(), partition="provisional_development")
    assert v.provenance.partition == "provisional_development"
    assert v.provenance.is_frozen is False


def test_a_frozen_partition_is_marked_frozen():
    v = mine(_rows(), partition="frozen_train")
    assert v.provenance.is_frozen is True


def test_excluded_papers_contribute_no_transforms():
    """A reserved programme must not donate a transform, even an innocuous one."""
    full = mine(_rows(), partition="provisional_development")
    held = mine(_rows(), partition="provisional_development", excluded_papers={"p3"})
    assert held.provenance.excluded_papers == {"p3"}
    for t in held:
        assert "p3" not in t.papers
    assert len(held) < len(full)


def test_exclusion_happens_before_mining_not_after():
    """p3's pairs must not even be counted as considered.

    The second assertion used to read `assert "p3" not in ... or True`, which is both vacuous and
    the OPPOSITE of what the exclusion contract requires: p3 must be RECORDED as excluded (so a
    reader of the provenance can see what was withheld) while contributing nothing to the
    denominator. Both halves are now asserted, and both can fail.
    """
    full = mine(_rows(), partition="provisional_development")
    held = mine(_rows(), partition="provisional_development", excluded_papers={"p3"})
    assert held.provenance.n_pairs_considered == 2
    assert held.provenance.n_pairs_considered < full.provenance.n_pairs_considered, (
        "p3's pairs were counted as considered and only dropped afterwards")
    assert "p3" in held.provenance.excluded_papers, (
        "an exclusion that is not recorded in the provenance is undetectable downstream")


def test_fingerprint_detects_an_edited_vocabulary_file():
    v = mine(_rows(), partition="provisional_development")
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "v.json")
        v.to_json(p)
        TransformVocabulary.from_json(p)          # round-trips
        payload = json.load(open(p))
        payload["provenance"]["partition"] = "frozen_train"   # relabel a provisional vocabulary
        json.dump(payload, open(p, "w"))
        with pytest.raises(ValueError, match="fingerprint mismatch"):
            TransformVocabulary.from_json(p)


# ---------------------------------------------------------------------------
# Weighting
# ---------------------------------------------------------------------------
def test_frequency_weighting_counts_papers_not_pairs():
    """One paper applying a transform three times must not outweigh three separate papers.

    This is the difference between a prior over medicinal-chemistry practice and a prior over
    which paper had the biggest SAR table.
    """
    v = mine(_rows(), partition="provisional_development")
    by_key = {t.key: t for t in v}
    three_pair_one_paper = [t for t in v if t.n_pairs >= 3]
    assert three_pair_one_paper, "fixture should produce a transform with 3 supporting pairs"
    for t in three_pair_one_paper:
        assert t.n_papers == 1, "three pairs from one paper is one paper of support"


def test_uniform_and_frequency_weights_differ_when_support_differs():
    v = mine(_rows(), partition="provisional_development")
    if len({t.n_papers for t in v}) > 1:
        assert v.weights_uniform() != v.weights_by_paper_support()


def test_weighting_refuses_a_transform_with_no_paper_support():
    """Zero support would be silently unreachable under proportional sampling."""
    v = TransformVocabulary([Transform(before="[*:1]C", after="[*:1]F", n_papers=0)],
                            VocabularyProvenance(partition="provisional_development"))
    with pytest.raises(ValueError, match="no paper support"):
        v.weights_by_paper_support()


# ---------------------------------------------------------------------------
# What it refuses to learn
# ---------------------------------------------------------------------------
def test_a_scaffold_sized_change_is_not_learned_as_a_local_transform():
    rows = [{"paper_id": "pX", "parent_smiles": "c1ccccc1",
             "product_smiles": "c1ccc2c(c1)ccc1c2cccc1C(=O)NCCCCCCCCCCN"}]
    v = mine(rows, partition="provisional_development")
    assert v.provenance.n_pairs_fragment_too_large >= 1 or len(v) == 0
    for t in v:
        from rdkit import Chem
        for frag in (t.before, t.after):
            if frag:
                m = Chem.MolFromSmiles(frag)
                if m is not None:
                    assert m.GetNumHeavyAtoms() <= MAX_FRAGMENT_HEAVY_ATOMS


def test_unparseable_pairs_are_counted_not_silently_dropped():
    rows = [{"paper_id": "pBad", "parent_smiles": "not_a_smiles", "product_smiles": "CC"}]
    v = mine(rows, partition="provisional_development")
    assert v.provenance.n_pairs_unparseable == 1


def test_a_stereochemistry_only_pair_yields_no_empty_transform():
    """Same heavy-atom graph, opposite configuration: refused, not learned as a no-op edit."""
    rows = [{"paper_id": "pS", "parent_smiles": "C[C@H](O)c1ccccc1",
             "product_smiles": "C[C@@H](O)c1ccccc1"}]
    v = mine(rows, partition="provisional_development")
    for t in v:
        assert not (t.before == "" and t.after == ""), "an empty transform would sample as a no-op"


def test_direction_is_part_of_the_transform_identity():
    fwd = Transform(before="[*:1]C", after="[*:1]F")
    assert fwd.reversed.key == ("[*:1]F", "[*:1]C")
    assert fwd.key != fwd.reversed.key


def test_ordering_is_deterministic_for_reproducible_sampling():
    a = mine(_rows(), partition="provisional_development")
    b = mine(list(reversed(_rows())), partition="provisional_development")
    assert [t.key for t in a] == [t.key for t in b]


# ---------------------------------------------------------------------------
# Applicability, and the two silent-failure modes it used to have
# ---------------------------------------------------------------------------
def test_applicable_finds_a_matching_transform_and_counts_sites():
    """Site ambiguity is surfaced, not resolved: one transform with several sites is one row."""
    rows = [{"paper_id": "p", "parent_smiles": "Cc1ccc(O)cc1", "product_smiles": "Clc1ccc(O)cc1"}]
    v = mine(rows, partition="provisional_development")
    assert len(v) == 1
    hits = v.applicable("Cc1ccc(N)cc1")
    assert hits, "a methyl-bearing arene must match a [*]C -> [*]Cl transform"
    _, t, n_sites = hits[0]
    assert n_sites >= 1


def test_both_dummy_spellings_parse():
    """ReplaceCore writes [1*]; the module constant is [*:1]. A mismatch is silent, so both work."""
    from src.covalentformer_eval.baselines.vocabulary import normalise_dummy
    assert normalise_dummy("[1*]C") == "[*]C"
    assert normalise_dummy("[*:1]C") == "[*]C"


def test_an_unparseable_fragment_raises_rather_than_looking_inapplicable():
    """Silence here would make every transform look inapplicable and the baseline emit nothing."""
    v = TransformVocabulary([Transform(before="this is not smiles", after="[1*]F", n_papers=1)],
                            VocabularyProvenance(partition="provisional_development"))
    with pytest.raises(ValueError, match="unparseable"):
        v.applicable("Cc1ccccc1")


def test_an_empty_before_fragment_is_never_stored():
    """An empty `before` is a substructure query that matches EVERY molecule.

    Me->CF3 produces one when the MCS pairs the two carbons, so it is refused and counted.
    """
    rows = [{"paper_id": "p1", "parent_smiles": "Cc1ccccc1",
             "product_smiles": "FC(F)(F)c1ccccc1"}]
    v = mine(rows, partition="provisional_development")
    for t in v:
        assert t.before.strip() != ""
    assert (v.provenance.n_pairs_addition_at_matched_atom
            + v.provenance.n_pairs_no_single_region) >= 1


def test_unparseable_fragments_are_not_counted_as_oversized():
    """Distinct failures need distinct counters; a 999 sentinel once hid our own broken output."""
    from src.covalentformer_eval.baselines.mine_transforms import _heavy_atoms
    assert _heavy_atoms("cC") is None          # not a molecule on its own
    assert _heavy_atoms("") == 0
    assert _heavy_atoms("CCO") == 3


def test_an_identity_transform_is_never_stored():
    """before == after applies as a no-op and spends budget producing parent copies.

    Real corpus mining produced one with 9 supporting pairs, so this is not hypothetical.
    """
    from src.covalentformer_eval.baselines.mine_transforms import _mcs_fragments
    rows = [{"paper_id": "p", "parent_smiles": "C[C@H](O)c1ccc(Cl)cc1",
             "product_smiles": "C[C@@H](O)c1ccc(Cl)cc1"}]
    v = mine(rows, partition="provisional_development")
    for t in v:
        assert t.before != t.after, "identity transform would sample as a no-op edit"
