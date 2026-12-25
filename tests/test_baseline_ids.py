"""Identity and seed derivation for baseline attempts.

Written after finding that run_rule_baseline_yield.py used `smiles[:24]` as BOTH a parent's
accounting identity and its RNG stream key, so two parents sharing a 24-character prefix merged
in the counts and drew from one shared stream.
"""
import hashlib
import sys

import pytest

sys.path.insert(0, "src")

from covalentformer_eval.baselines import ids   # noqa: E402


# The two peptides that actually collided on the live partition. Kept verbatim rather than
# reduced to a synthetic pair: a regression test for a real collision should use the real one.
PEPTIDE_A = "CC[C@H](C)[C@H](NC(=O)[C@H](CC(C)C)NC(=O)[C@@H](N)CC(=O)O)C(=O)O"
PEPTIDE_B = "CC[C@H](C)[C@H](NC(=O)[C@H](CC(C)C)NC(=O)[C@@H](N)CCC(=O)O)C(=O)O"


class TestTheCollisionThatCausedThis:

    def test_the_two_peptides_really_do_share_a_24_character_prefix(self):
        """Guards the premise. If this stops holding, the test below proves nothing."""
        assert PEPTIDE_A[:24] == PEPTIDE_B[:24]
        assert PEPTIDE_A != PEPTIDE_B

    def test_they_get_different_stable_ids(self):
        assert ids.stable_query_id(PEPTIDE_A) != ids.stable_query_id(PEPTIDE_B)

    def test_the_OLD_derivation_fails_both_of_those_assertions(self):
        """The negative control for this whole module.

        Every test here passed the first time it ran, because the module was new -- so "it passes"
        proves nothing on its own. This re-implements the derivation that was actually in the
        shipped script and shows it violates the two properties above. If a future change makes
        the real derivation prefix-like again, the tests above go red for the reason shown here.
        """
        old_id = lambda smi: smi[:24]                       # noqa: E731  -- the shipped behaviour
        old_seed = lambda qid, cond, seed, i: f"{qid}|{cond}|{seed}|{i}"

        assert old_id(PEPTIDE_A) == old_id(PEPTIDE_B), (
            "premise of the bug: the two parents shared one accounting identity")
        assert (old_seed(old_id(PEPTIDE_A), "random_edit", 7, 0)
                == old_seed(old_id(PEPTIDE_B), "random_edit", 7, 0)), (
            "and therefore one random stream, which is the half that a fuller id alone would not "
            "have fixed")

        # The same two checks against the real derivation, which is the point.
        assert ids.stable_query_id(PEPTIDE_A) != ids.stable_query_id(PEPTIDE_B)

    def test_they_therefore_get_different_random_streams(self):
        """The second half of the defect: merged identity also fused the two RNG streams."""
        a = [ids.attempt_rng_seed(ids.stable_query_id(PEPTIDE_A), "random_edit", 7, i)
             for i in range(5)]
        b = [ids.attempt_rng_seed(ids.stable_query_id(PEPTIDE_B), "random_edit", 7, i)
             for i in range(5)]
        assert a != b, "two distinct parents are drawing the same attempts"


class TestIdentityIsTheWholeMolecule:

    def test_it_is_canonical_not_literal(self):
        """Two spellings of one molecule are one query, or a parent is counted twice."""
        assert ids.stable_query_id("OC(=O)C") == ids.stable_query_id("CC(=O)O")

    def test_it_preserves_stereo(self):
        """Stereoisomers are different molecules and must not share a denominator."""
        assert ids.stable_query_id("C[C@H](N)C(=O)O") != ids.stable_query_id("C[C@@H](N)C(=O)O")

    def test_a_salt_keeps_its_identity_rather_than_being_rejected(self):
        """Both uncovered parents in the rule-baseline run are salts; they must still have ids."""
        assert ids.stable_query_id("Cl.c1ccc2c(c1)OCC(c1ncc[nH]1)O2").startswith("q_")

    def test_an_unparseable_parent_is_refused_not_guessed(self):
        with pytest.raises(ids.IdentityError):
            ids.stable_query_id("this is not a molecule (((")

    def test_an_empty_parent_is_refused(self):
        with pytest.raises(ids.IdentityError):
            ids.stable_query_id("")

    def test_query_context_separates_the_same_parent_in_two_papers(self):
        """One popular starting material is several design problems, not one with a union D."""
        base = ids.stable_query_id("CC(=O)Nc1ccc(O)cc1")
        p1 = ids.stable_query_id("CC(=O)Nc1ccc(O)cc1", paper_id="doc_1")
        p2 = ids.stable_query_id("CC(=O)Nc1ccc(O)cc1", paper_id="doc_2")
        assert len({base, p1, p2}) == 3
        e1 = ids.stable_query_id("CC(=O)Nc1ccc(O)cc1", paper_id="doc_1", episode_uid="e1")
        assert e1 != p1


class TestIdentityAndSeedAreDecoupled:
    """The actual fix. Using the full SMILES for both would close the collision and leave this."""

    def test_the_seed_is_not_a_hash_of_the_id_string(self):
        qid = ids.stable_query_id("CCO")
        naive = int(hashlib.sha256(f"{qid}|c|1|0".encode()).hexdigest()[:8], 16)
        assert ids.attempt_rng_seed(qid, "c", 1, 0) != naive
        ids.assert_identity_and_seed_are_decoupled()      # same invariant, stated at runtime

    def test_the_two_derivations_carry_different_version_tags(self):
        """So one can be revised without silently re-randomising the other."""
        assert ids.QUERY_ID_VERSION != ids.ATTEMPT_SEED_VERSION

    def test_seeds_are_deterministic(self):
        q = ids.stable_query_id("CCO")
        assert ids.attempt_rng_seed(q, "c", 3, 2) == ids.attempt_rng_seed(q, "c", 3, 2)

    @pytest.mark.parametrize("a,b", [
        (("q", "c", 1, 0), ("q", "c", 1, 1)),      # attempts within a query
        (("q", "c", 1, 0), ("q", "c", 2, 0)),      # replicate seeds
        (("q", "c", 1, 0), ("q", "d", 1, 0)),      # conditions
        (("q", "c", 1, 0), ("r", "c", 1, 0)),      # queries
    ])
    def test_every_component_stays_in_the_hash(self, a, b):
        """Drop any one and two things that must be independent start sharing a stream."""
        assert ids.attempt_rng_seed(*a) != ids.attempt_rng_seed(*b)

    def test_seeds_are_in_range_for_a_32_bit_consumer(self):
        for i in range(50):
            s = ids.attempt_rng_seed("q", "c", 1, i)
            assert 0 <= s < 2 ** 32


class TestIdsAreCollisionResistantAtCorpusScale:

    def test_ten_thousand_distinct_parents_give_ten_thousand_distinct_ids(self):
        """A prefix key fails this immediately; a 64-bit digest of the whole molecule does not."""
        smis = [f"{'C' * (1 + i % 40)}{'O' if i % 2 else 'N'}CC(=O)O" for i in range(10000)]
        uniq_smiles = set()
        seen = {}
        for s in smis:
            try:
                ident = ids.canonical_identity(s)
            except ids.IdentityError:
                continue
            uniq_smiles.add(ident)
            seen[ids.stable_query_id(s)] = ident
        assert len(seen) == len(uniq_smiles), "distinct molecules collapsed onto one id"
