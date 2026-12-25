"""Which queries a decoding budget could explain, and whether that differs between arms.

WHY THE REPORTABLE OBJECT IS OVERLAP AND NOT CONCENTRATION

A truncation rate quoted per arm averages away its structure: one ChemDFM query hit the 192-token
ceiling on 25 of 50 attempts while the stream-wide rate was 1.82%. The obvious next move is to
report how concentrated the rate is -- and that answers the wrong question.

Concentration says the rate is lumpy. It cannot say whether the lumps explain an arm gap. A
perfectly concentrated profile that is IDENTICAL ACROSS ARMS confounds nothing; a mild one falling
on different queries per arm confounds everything. **The confound is per-arm non-overlap**, and a
concentration index is blind to precisely that distinction.

So this module reports:

  * the budget-affected subset per arm, by query id, named rather than counted;
  * the pairwise overlap between arms, and whether one arm's subset is nested in another's;
  * Hit@k with that subset excluded, as a STATED SECONDARY with both denominators written out.

The exclusion shrinks a denominator, which is the defect this project has spent a day fighting, so
it is never reported alone and never substitutes for the primary. The primary answers "is the
method better". The secondary answers "does the comparison survive removing the queries a budget
could explain". Both are real questions and neither is the other's correction; if they disagree,
the disagreement is the finding.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Sequence, Set


def _get(a, key):
    return getattr(a, key, None) if hasattr(a, "status") else a.get(key)


def truncation_affected_queries(attempts: Iterable) -> Set[str]:
    """Query ids where AT LEAST ONE attempt hit the token ceiling.

    Any, not a majority: a single truncated attempt means the budget was reachable for that
    query, and the question this feeds is whether a budget difference could explain a gap -- not
    whether it usually does.
    """
    out: Set[str] = set()
    for a in attempts:
        if _get(a, "hit_token_limit"):
            qid = _get(a, "query_id")
            if qid is not None:
                out.add(str(qid))
    return out


def exposure_by_arm(arms: Mapping[str, Iterable]) -> dict:
    """Per-arm budget-affected subsets, their overlap, and the relation between them.

    `relation` is the part a reader needs and a count cannot give:

      identical  -- every arm truncates on the same queries; a budget difference cannot be
                    carrying any gap between them
      nested     -- one arm's subset contains another's; the exposure difference is exactly the
                    set difference, which is a number rather than an adjective
      crossing   -- the subsets overlap partially; each arm is exposed on queries the other is
                    not, and no single exclusion makes them comparable
      disjoint   -- no shared exposure at all
    """
    subsets = {name: truncation_affected_queries(att) for name, att in arms.items()}
    names = sorted(subsets)
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            sa, sb = subsets[a], subsets[b]
            if sa == sb:
                rel = "identical"
            elif sa < sb or sb < sa:
                rel = "nested"
            elif sa & sb:
                rel = "crossing"
            else:
                rel = "disjoint"
            pairs.append({
                "arms": [a, b], "relation": rel,
                "n_shared": len(sa & sb),
                "only_in_%s" % a: sorted(sa - sb),
                "only_in_%s" % b: sorted(sb - sa),
            })
    union: Set[str] = set()
    for s in subsets.values():
        union |= s
    return {
        "affected_by_arm": {k: sorted(v) for k, v in subsets.items()},
        "n_affected_by_arm": {k: len(v) for k, v in subsets.items()},
        "any_arm_affected": sorted(union),
        "n_any_arm_affected": len(union),
        "pairwise": pairs,
        "note": ("`any_arm_affected` is the budget-affected subset to exclude in the stated "
                 "secondary. `relation` is what decides whether a budget difference could carry "
                 "an arm gap at all: identical subsets cannot, nested subsets differ by exactly "
                 "the listed ids, crossing subsets cannot be made comparable by one exclusion."),
    }


def hits_excluding(per_query_hits: Mapping[str, bool], exclude: Sequence[str]) -> dict:
    """Hit@k over the full set AND over the set with `exclude` removed, both denominators shown.

    Returned together and labelled, because reporting the second alone is the shrinking
    denominator this project keeps finding: a figure over a subset chosen after seeing the data
    reads as a correction to the first rather than a different question.
    """
    ex = set(exclude)
    kept = {q: h for q, h in per_query_hits.items() if q not in ex}
    removed = {q: h for q, h in per_query_hits.items() if q in ex}
    return {
        "primary": {"hits": sum(1 for h in per_query_hits.values() if h),
                    "n": len(per_query_hits),
                    "what_it_answers": "is the method better"},
        "secondary_excluding_budget_affected": {
            "hits": sum(1 for h in kept.values() if h), "n": len(kept),
            "excluded_ids": sorted(ex & set(per_query_hits)),
            "hits_among_excluded": sum(1 for h in removed.values() if h),
            "what_it_answers": ("does the comparison survive removing the queries a decoding "
                               "budget could explain"),
        },
        "never": ("The secondary does not replace the primary. If they disagree, the "
                  "disagreement is the finding and belongs in the text, not a footnote."),
    }
