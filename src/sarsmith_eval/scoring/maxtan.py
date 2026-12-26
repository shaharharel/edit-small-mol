"""MaxTan@K -- closest published neighbour at a fixed budget (spec §7).

MaxTan answers "who got closer when everyone missed?". It is a **diagnostic**: it never gates
success, never grants near-hit credit, and never ranks methods on its own.

The spec's semantics are specific, and three of them are easy to get backwards:

* **Empty U_K scores 0 AND raises a failure flag** -- it is a failure to produce anything, not an
  absence of ground truth. The failure rate is reported alongside the mean.
* **Empty reference set R is NA** -- there is nothing to be close to, so the query is excluded from
  the mean rather than scored 0. (An earlier implementation returned ``None`` for both cases,
  which silently dropped generation failures out of the denominator and flattered any method that
  produced nothing.)
* **A score of 1.0 is not necessarily a hit.** Exact recovery always scores 1, but a Morgan
  fingerprint collision also scores 1 while being a different molecule. Hit requires exact
  canonical identity, so every non-identical score-1 case is counted and reported.

Ties are broken deterministically: exact identity first, then earliest attempt, then reference id.
Same U_K as Hit@K, same macro aggregation as Hit, Morgan radius 2 / 2048 bits / chirality on.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from rdkit import DataStructs

from ..molkey import mol_key
from .metrics import AttemptStream, _fp, unique_non_parent

#: Pinned so a cached fingerprint can never be read back under different settings.
FINGERPRINT_VERSION = "morgan-r2-2048-chiral"


@dataclass
class MaxTanResult:
    query_id: str
    k: int
    value: Optional[float]                 # None only when the reference set is empty (NA)
    na: bool = False                       # reference set empty
    failure: bool = False                  # U_K empty: scored 0, counted as a failure
    winning_generated: Optional[str] = None
    winning_reference: Optional[str] = None
    attempt_rank: Optional[int] = None     # 1-based rank of the winning generation within U_K
    exact_identity: bool = False
    collision: bool = False                # value == 1.0 but the molecules differ
    n_u_k: int = 0
    n_references: int = 0

    @property
    def scored(self) -> bool:
        """Included in the macro mean. A FAILURE is scored (0.0) and counted; only NA is not."""
        return not self.na

    @property
    def measured(self) -> bool:
        """This query yielded an actual measurement, so a PAIRED TEST may use it.

        ``scored`` and ``measured`` differ exactly on failures, and the difference matters:

        * For the macro MEAN a failure must count as 0.0. Excluding it would drop generation
          failures out of the denominator and flatter any method that produced nothing -- the
          bug this module's docstring records as already having been fixed once.
        * For a SIGNIFICANCE TEST a failure is not a measurement of dissimilarity. Feeding 0.0
          into a paired test states that the arm produced a maximally dissimilar molecule, when
          it produced no molecule at all. Measured on the real panel: M0-Y frozen produced ZERO
          molecules on 46 of 46 queries under the contract policy, and a Wilcoxon over its
          ``value`` returned a 0/46 landslide at p<0.0001 -- authority an empty stream has not
          earned.

        So the mean keeps charging for silence and the test refuses to interpret it.
        """
        return not self.na and not self.failure



def _refuse_a_bare_string(references, *, param: str = "references"):
    """A `str` satisfies `Iterable[str]`, so a single SMILES passed bare iterates as CHARACTERS.

    MEASURED, not hypothetical. `max_tanimoto_at_k(stream, references=REF, k=1)` returns **0.0**
    where `references=[REF]` returns **1.0** on the same data: a perfect match reads as a total
    miss. Nothing raises, nothing warns, and the result is a SCORING NUMBER -- plausible,
    publishable and wrong, with the same signature as a genuine zero.

    That is strictly worse than the `parse_completion(text, 'M2')` case that motivated this, where
    a bad call at least produced an error eventually. Here it produces a number, and a zero on this
    axis is exactly what a real failure looks like.

    Every current caller passes a list or `sorted(...)`. This exists so the next one cannot do it
    silently -- the type hint is satisfied and no checker complains.
    """
    if isinstance(references, str):
        raise TypeError(
            "%s must be a SEQUENCE of SMILES, not a single string: %r would iterate as %r and be "
            "scored against individual characters, returning a plausible 0.0 instead of raising. "
            "Pass [%r]." % (param, references, list(references)[:6], references))


def max_tan_at_k(
    stream: AttemptStream,
    references: Iterable[str],
    k: int,
    reference_ids: Optional[Sequence[str]] = None,
) -> MaxTanResult:
    """MaxTan for one query at budget K, with the winning pair and its provenance."""
    _refuse_a_bare_string(references)
    u_k, *_ = unique_non_parent(stream, k)
    refs = [r for r in references if r]
    ref_ids = list(reference_ids) if reference_ids is not None else list(refs)

    res = MaxTanResult(query_id=stream.query_id, k=k, value=None,
                       n_u_k=len(u_k), n_references=len(refs))

    if not refs:
        res.na = True                      # nothing to be close to
        return res
    if not u_k:
        res.value = 0.0                    # produced nothing: a failure, not an NA
        res.failure = True
        return res

    # u_k holds CANONICAL keys, so references must be canonicalised before any identity test.
    # Comparing a canonical key against a raw input SMILES never matches, which would mark every
    # exact recovery as a fingerprint collision instead of a hit.
    ref_pairs: List[Tuple[str, str, object]] = []
    for rid, r in zip(ref_ids, refs):
        rk = mol_key(r).key
        f = _fp(r)
        if f is not None and rk is not None:
            ref_pairs.append((str(rid), rk, f))
    if not ref_pairs:
        res.na = True                      # references exist but none are parseable
        return res

    best = -1.0
    best_tuple: Optional[Tuple[bool, int, str, str, str]] = None

    for rank, g in enumerate(u_k, start=1):
        gf = _fp(g)
        if gf is None:
            continue
        for rid, r, rf in ref_pairs:
            v = DataStructs.TanimotoSimilarity(gf, rf)
            ident = g == r
            # tie-break: exact identity, then earliest attempt, then reference id
            cand = (not ident, rank, str(rid), g, r)
            if v > best or (v == best and best_tuple is not None and cand < best_tuple):
                best = v
                best_tuple = cand

    if best_tuple is None:                 # nothing parseable was generated
        res.value = 0.0
        res.failure = True
        return res

    _, rank, rid, g, r = best_tuple
    res.value = float(best)
    res.winning_generated = g
    res.winning_reference = rid
    res.attempt_rank = rank
    res.exact_identity = g == r
    res.collision = (best >= 1.0) and not res.exact_identity
    return res



def paired_measured(
    results_a: Sequence[MaxTanResult], results_b: Sequence[MaxTanResult]
) -> dict:
    """Align two arms' MaxTan for a paired test, on queries where BOTH were measured.

    Returns the aligned values plus the denominators a paired statistic must carry: how many
    queries each side failed to produce anything for, and how many were dropped. A caller that
    reports a p-value without ``n_paired`` and ``excluded_*`` beside it is reporting a test whose
    population it has not stated.
    """
    a = {r.query_id: r for r in results_a}
    b = {r.query_id: r for r in results_b}
    common = sorted(set(a) & set(b))
    paired = [(q, a[q].value, b[q].value) for q in common
              if a[q].measured and b[q].measured]
    return {
        "query_ids": [q for q, _, _ in paired],
        "a_values": [x for _, x, _ in paired],
        "b_values": [y for _, _, y in paired],
        "n_paired": len(paired),
        "n_common_queries": len(common),
        "excluded_a_produced_nothing": sum(1 for q in common if a[q].failure),
        "excluded_b_produced_nothing": sum(1 for q in common if b[q].failure),
        "excluded_na": sum(1 for q in common if a[q].na or b[q].na),
        "note": ("Queries where either arm produced NO molecule are excluded from the paired "
                 "test and counted here instead. They are still charged as 0.0 in the macro "
                 "mean -- silence is a failure for the mean and a non-measurement for the test."),
    }

def aggregate_maxtan(results: Sequence[MaxTanResult]) -> dict:
    """Macro mean over scored queries, with the denominators the spec requires."""
    scored = [r for r in results if r.scored]
    vals = [r.value for r in scored if r.value is not None]
    failures = [r for r in scored if r.failure]
    collisions = [r for r in results if r.collision]
    return {
        "n_queries": len(results),
        "n_na_empty_references": sum(1 for r in results if r.na),
        "n_scored": len(scored),
        "mean_maxtan": mean(vals) if vals else None,
        "n_failures_empty_u_k": len(failures),
        "failure_rate": (len(failures) / len(scored)) if scored else None,
        "n_nonidentical_score_1": len(collisions),
        "collision_examples": [(r.query_id, r.winning_generated) for r in collisions[:5]],
        "fingerprint_version": FINGERPRINT_VERSION,
        "note": (
            "Diagnostic only. A score of 1.0 is not a hit: Hit requires exact canonical identity, "
            "and fingerprint collisions also score 1. Empty U_K scores 0 and is counted as a "
            "failure; an empty reference set is NA and excluded from the mean. Larger reference "
            "sets inflate maxima, so methods compare only on identical reference sets and budgets."
        ),
    }


def all_miss_mask(
    hits_by_method: Dict[str, Dict[str, bool]],
) -> List[str]:
    """Query ids missed by EVERY method (spec §7).

    Built from the union of query ids so it cannot depend on method order or on which method
    happens to be listed first. A query absent from a method's results counts as a miss for that
    method, because a method that returned nothing did not hit.
    """
    all_queries = sorted({q for hits in hits_by_method.values() for q in hits})
    return [q for q in all_queries
            if not any(hits_by_method[m].get(q, False) for m in sorted(hits_by_method))]


def parent_baseline_maxtan(
    stream: AttemptStream, references: Iterable[str],
    reference_ids: Optional[Sequence[str]] = None,
) -> Optional[float]:
    """Max similarity of the UNCHANGED parent to R (spec §7 reference column).

    Copying the parent cannot score as a hit, but this says how close doing nothing already gets,
    which is the baseline any MaxTan gain is measured against.
    """
    _refuse_a_bare_string(references)
    refs = [r for r in references if r]
    if not refs:
        return None
    pf = _fp(stream.parent_smiles)
    if pf is None:
        return None
    best = 0.0
    for r in refs:
        rf = _fp(r)
        if rf is not None:
            best = max(best, DataStructs.TanimotoSimilarity(pf, rf))
    return best


def paired_gain_over_parent(
    results: Sequence[MaxTanResult], parent_values: Dict[str, Optional[float]]
) -> dict:
    """Paired MaxTan gain over the do-nothing baseline, on queries where both are defined."""
    pairs = [
        (r.value, parent_values[r.query_id])
        for r in results
        if r.scored and r.value is not None
        and parent_values.get(r.query_id) is not None
    ]
    if not pairs:
        return {"n_paired": 0, "mean_gain": None}
    gains = [a - b for a, b in pairs]
    return {
        "n_paired": len(pairs),
        "mean_maxtan": mean(a for a, _ in pairs),
        "mean_parent_baseline": mean(b for _, b in pairs),
        "mean_gain": mean(gains),
        "n_below_parent": sum(1 for g in gains if g < 0),
        "note": "Interpretation only; a gain here is not evidence of potency or of a correct edit.",
    }
