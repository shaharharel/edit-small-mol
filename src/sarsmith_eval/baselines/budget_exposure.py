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


def _has(a, field: str) -> bool:
    """Whether the row CARRIES the field, regardless of its value."""
    if isinstance(a, Mapping):
        return field in a
    return hasattr(a, field)


def truncation_affected_queries(attempts: Iterable) -> Set[str]:
    """Query ids where AT LEAST ONE attempt hit the token ceiling.

    Any, not a majority: a single truncated attempt means the budget was reachable for that
    query, and the question this feeds is whether a budget difference could explain a gap -- not
    whether it usually does.
    """
    rows = list(attempts)
    out: Set[str] = set()
    n_field = 0
    n_qid = 0
    for a in rows:
        if _has(a, "hit_token_limit"):
            n_field += 1
        qid = _get(a, "query_id")
        if qid is not None:
            n_qid += 1
        if _get(a, "hit_token_limit"):
            if qid is not None:
                out.add(str(qid))

    # AN EMPTY SET HAS TWO CAUSES AND THEY LICENSE OPPOSITE CONCLUSIONS. "Measured, nothing
    # truncated" says a budget difference cannot be carrying a gap; "the field is not on these
    # rows" says nothing at all. Returning set() for both is how an unmeasured arm became a
    # zero-exposure arm, turned a CROSSING relation into a NESTED one, and licensed a secondary
    # the pre-registered policy forbids. The field lives on the RAW evidence rows, not on
    # predictions.jsonl, so passing the wrong file is the easy way to land here.
    if rows and n_field == 0:
        raise ValueError(
            "no attempt carries `hit_token_limit`: exposure is UNMEASURED on these rows, not "
            "zero. Pass the raw evidence rows (raw_log.jsonl), not predictions.jsonl. If the "
            "method genuinely has no decode ceiling, exclude the arm rather than passing rows "
            "that read as unexposed."
        )
    if rows and n_qid == 0:
        raise ValueError(
            "no attempt carries `query_id`: these rows cannot be attributed to a query. On a "
            "raw evidence file the id is embedded in `attempt_uid`; parse it and validate the "
            "parse against predictions.jsonl before trusting the result."
        )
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


#: What ships for each relation, PRE-REGISTERED before the data existed (coordinator's ruling,
#: recorded 2026-12-25 while the ChemDFM stream was still at 33/48).
#:
#: This is code rather than a note because the risk it guards against is choosing the exclusion
#: that makes a comparison legible AFTER seeing which arm it favours -- the same move as tuning a
#: parser after seeing its effect on a score, performed on the analysis instead of the code. A
#: pre-registration enforced by memory is not enforced.
RELATION_POLICY = {
    "identical": {
        "ship_secondary": False,
        "statement": ("Every arm truncates on the same queries, so a decoding-budget difference "
                      "cannot be carrying any gap between them. The excluded-subset secondary is "
                      "NOT shipped: it cannot differ from the primary for any reason a reader "
                      "cares about, and an uninformative secondary beside a headline reads as a "
                      "hedge."),
    },
    "nested": {
        "ship_secondary": True,
        "statement": ("One arm's exposed subset contains the other's. The set difference IS the "
                      "exposure attributable to the budget and is named by id. This is the case "
                      "the secondary was designed for and the one where it does real work."),
    },
    "crossing": {
        "ship_secondary": False,
        "statement": ("The subsets overlap partially, so THERE IS NO EXCLUSION THAT MAKES THE "
                      "ARMS COMPARABLE. Excluding the union drops queries where only one arm was "
                      "exposed and over-corrects against the arm with the smaller subset; "
                      "excluding the intersection leaves each arm's private exposure in place and "
                      "under-corrects. What ships is the primary, both subsets by id, and the "
                      "statement that the budget confound is NOT SEPARABLE on this population -- "
                      "a weaker claim than either exclusion would license, and the true one."),
    },
    "disjoint": {
        "ship_secondary": False,
        "statement": ("Each arm's exposure is entirely its own, so the comparison is confounded "
                      "end to end and no exclusion repairs it. The strongest form of `crossing`, "
                      "and it is said plainly rather than corrected."),
    },
}


def report_for_relation(relation: str, exposure: dict, per_query_hits=None) -> dict:
    """Assemble what ships, enforcing the pre-registered policy for this relation.

    Refuses to compute the excluded-subset secondary for any relation that does not license it,
    rather than computing it and leaving the decision to whoever reads the output. The secondary
    is the figure with a shrunken denominator; making it unavailable is stronger than making it
    discouraged.
    """
    if relation not in RELATION_POLICY:
        raise ValueError("unknown relation %r; expected one of %s"
                         % (relation, sorted(RELATION_POLICY)))
    policy = RELATION_POLICY[relation]
    out = {
        "relation": relation,
        "statement": policy["statement"],
        "affected_by_arm": exposure.get("affected_by_arm", {}),
        "secondary_shipped": policy["ship_secondary"],
    }
    if not policy["ship_secondary"]:
        out["secondary_withheld_because"] = policy["statement"]
        return out
    if per_query_hits is None:
        raise ValueError("relation %r ships the secondary, so per_query_hits is required"
                         % relation)
    out["hits"] = hits_excluding(per_query_hits, exposure.get("any_arm_affected", []))
    return out
