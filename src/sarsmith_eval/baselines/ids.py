"""Stable identities for baseline attempts, and seeds that are NOT derived from them.

WHY THIS MODULE EXISTS
----------------------
``run_rule_baseline_yield.py`` used ``p["smiles"][:24]`` as a parent's ``query_id``. That one
string was doing two unrelated jobs at once:

    1. ACCOUNTING IDENTITY -- which parent an attempt belongs to, and therefore the denominator
       every per-parent rate is computed over.
    2. RANDOM SEED MATERIAL -- ``random.Random(f"{query_id}|{condition}|{seed}|{i}")``.

Truncation made both wrong together. Two parents sharing a 24-character prefix merged in the
counts AND drew from one shared random stream -- the correlation ``rules`` own docstring forbids.
It was not hypothetical: two peptides on the live partition share ``CC[C@H](C)[C@H](NC(=O)[C``,
which collapsed the parent denominator from 48 to 47.

Using the full SMILES for both fixes the collision and leaves the coupling. That coupling is the
actual defect, because it means a change to how a query is NAMED silently changes which NOISE it
draws, and a run cannot be renamed without being re-randomised. So:

**Identity and seed are derived here by two separate, domain-separated hashes.** Each has its own
prefix, so no input can make one alias the other, and either derivation can be revised without
touching the other. ``attempt_rng_seed`` takes the query id as an INPUT -- attempts must stay
reproducible per query -- but the seed is a different function of it, not the same string reused.

IDENTITY IS BUILT FROM THE WHOLE CANONICAL MOLECULE, never a prefix of a SMILES string: a prefix
is not an identity, it is a guess that two molecules that start alike are the same molecule.
"""
from __future__ import annotations

import hashlib
from typing import Optional

from ..molkey import mol_key

# Bump either when its derivation changes. They are deliberately separate: revising how a query is
# named must not silently re-randomise which draws it gets, and vice versa.
QUERY_ID_VERSION = "cfeval-queryid-1"
ATTEMPT_SEED_VERSION = "cfeval-attemptseed-1"

_ID_HEX = 16        # 64 bits over a corpus of ~1e5 parents: collision odds ~2.7e-10


class IdentityError(ValueError):
    """Raised when an identity cannot be derived, rather than returning a plausible wrong one."""


def canonical_identity(smiles: str) -> str:
    """The full canonical, stereo- and charge-preserving identity of one molecule.

    Delegates to ``molkey.mol_key`` so a parent's identity here is the SAME identity the scorer
    uses. Deriving it independently would let a parent count as one molecule for accounting and a
    different one for scoring.
    """
    if not smiles or not str(smiles).strip():
        raise IdentityError("cannot derive an identity from an empty SMILES")
    k = mol_key(smiles)
    key = getattr(k, "key", None) or getattr(k, "smiles", None)
    if not key:
        raise IdentityError(
            f"RDKit could not canonicalise {smiles[:60]!r}; refusing to fall back to the raw "
            "string, which would make an unparseable molecule its own identity")
    return str(key)


def stable_query_id(parent_smiles: str, *, paper_id: Optional[str] = None,
                    episode_uid: Optional[str] = None, extra: str = "") -> str:
    """A stable, collision-resistant id for one design problem.

    The molecule is identified by its WHOLE canonical structure. Query context is included
    because the same starting material can be the parent of several distinct design problems in
    different papers or episodes; without it those collapse into one query whose reference set is
    the union, and a method gets credit for recovering another paper's answer.
    """
    ident = canonical_identity(parent_smiles)
    payload = "|".join([QUERY_ID_VERSION, ident, paper_id or "", episode_uid or "", extra or ""])
    return "q_" + hashlib.sha256(payload.encode()).hexdigest()[:_ID_HEX]


def attempt_rng_seed(query_id: str, condition_id: str, seed: int, attempt_index: int) -> int:
    """A 32-bit seed for one attempt, from a SEPARATE namespace to the query id.

    Deliberately a different function of the same inputs rather than the id string reused as a
    stream key: see this module's docstring. Every component stays in the hash, so attempts within
    a query, replicate seeds, and queries all remain independent of one another.
    """
    payload = "|".join([ATTEMPT_SEED_VERSION, str(query_id), str(condition_id), str(int(seed)),
                        str(int(attempt_index))])
    return int(hashlib.sha256(payload.encode()).hexdigest()[:8], 16)


def assert_identity_and_seed_are_decoupled() -> None:
    """A runtime statement of the invariant, for callers that want to assert it explicitly."""
    qid = stable_query_id("CCO")
    if attempt_rng_seed(qid, "c", 1, 0) == int(
            hashlib.sha256(f"{qid}|c|1|0".encode()).hexdigest()[:8], 16):
        raise AssertionError(
            "the attempt seed is just a hash of the id string with no domain separation; "
            "renaming a query would re-randomise it")
