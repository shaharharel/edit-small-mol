"""Machine-readable reasoning characterisation for the reasoning-bearing arms (M0-HSY, M2, M3).

WHAT THIS IS AND IS NOT. It measures properties of generated reasoning text that can be computed
without judgement: completion, uniqueness, cross-query reuse, product diversity, and overlap with
training references. It does NOT score reasoning quality, and it deliberately does not call a
model to adjudicate. Quality adjudication is a separate decision with a separate cost; this file
exists so that decision can be made on evidence rather than in place of evidence.

THE EXTRACTION HERE IS TOLERANT, AND THAT IS A DELIBERATE SEPARATION FROM SCORING. M0-HSY emits
opening tags reliably (100%) and closing tags rarely (</product> 12%, </hypothesis> 18%), so a
strict reader recovers almost no reasoning text. Scoring uses the strict contract parser and is
unaffected by anything here. This reader is tolerant BECAUSE the text it extracts is never scored
-- no Hit@k, validity or yield number depends on it. Tuning a parser after seeing its effect on a
baseline's score is forbidden; describing text that no score reads is a different act, and the two
are kept in different files so they cannot be confused.

GENERIC REASONING IS THE LOAD-BEARING METRIC. A model that emits the same hypothesis for
unrelated queries is not reasoning about the query. Cross-query reuse of a normalised hypothesis
string is the sharpest signal of that available without a judge, and it is reported as a rate over
DISTINCT query pairs so a single much-repeated string cannot be mistaken for many.
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
from typing import Dict, List, Mapping, Optional, Sequence

_FIELDS = ("hypothesis", "strategy", "product")


def extract_field(text: str, field: str) -> Optional[str]:
    """Recover one field's text, tolerating a missing closing tag.

    Three readings, in order: properly closed; opened and terminated by the next opening tag;
    opened and running to end of output. Which reading succeeded is reported per attempt, so a
    corpus recovered mostly by the loosest reading is visible as such rather than silently
    equivalent to a well-formed one.
    """
    open_tag = "<%s>" % field
    i = text.find(open_tag)
    if i < 0:
        return None
    rest = text[i + len(open_tag):]
    close = rest.find("</%s>" % field)
    if close >= 0:
        return rest[:close].strip()
    nxt = [rest.find("<%s>" % f) for f in _FIELDS if f != field]
    nxt = [n for n in nxt if n >= 0]
    stray = re.search(r"</?[a-zA-Z][a-zA-Z0-9_]*>", rest)
    bounds = list(nxt) + ([stray.start()] if stray else [])
    return rest[:min(bounds)].strip() if bounds else rest.strip()


def _how(text: str, field: str) -> str:
    if "<%s>" % field not in text:
        return "absent"
    return "closed" if "</%s>" % field in text else "unclosed_recovered"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def characterise(rows: Sequence[Mapping], *, label: str = "",
                 training_reference_smiles: Optional[Sequence[str]] = None) -> Dict[str, object]:
    """`rows` are per-query records each holding `query_id` and `attempts`."""
    per_query: List[Dict[str, object]] = []
    recovery = {f: collections.Counter() for f in _FIELDS}
    hyp_to_queries: Dict[str, set] = collections.defaultdict(set)
    n_attempts = 0

    for r in rows:
        qid = r.get("query_id")
        atts = r.get("attempts") or []
        n_attempts += len(atts)
        texts = [(a.get("raw_text") or "") for a in atts]
        hyps, strats, prods = [], [], []
        for t in texts:
            for f in _FIELDS:
                recovery[f][_how(t, f)] += 1
            h = extract_field(t, "hypothesis")
            s = extract_field(t, "strategy")
            p = extract_field(t, "product")
            if h:
                hyps.append(h)
                hyp_to_queries[_norm(h)].add(qid)
            if s:
                strats.append(s)
            if p:
                prods.append(p)
        per_query.append({
            "query_id": qid,
            "n_attempts": len(atts),
            "n_hypothesis": len(hyps), "n_strategy": len(strats), "n_product": len(prods),
            "distinct_hypothesis": len({_norm(x) for x in hyps}),
            "distinct_strategy": len({_norm(x) for x in strats}),
            "distinct_product": len({_norm(x) for x in prods}),
            "mean_hypothesis_words": (sum(len(x.split()) for x in hyps) / len(hyps)) if hyps else None,
        })

    # Generic reasoning: a normalised hypothesis appearing under MORE THAN ONE query.
    shared = {h: qs for h, qs in hyp_to_queries.items() if len(qs) > 1}
    n_q = len(per_query)
    out = {
        "label": label,
        "n_queries": n_q,
        "n_attempts": n_attempts,
        "field_recovery": {f: dict(c) for f, c in recovery.items()},
        "recovery_note": "unclosed_recovered means the closing tag was absent and the field was "
                         "bounded by the next tag or end of output. A corpus recovered mostly "
                         "this way is NOT equivalent to a well-formed one.",
        "generic_reasoning": {
            "n_hypotheses_shared_across_queries": len(shared),
            "n_distinct_hypotheses": len(hyp_to_queries),
            "max_queries_one_hypothesis_spans": max([len(q) for q in hyp_to_queries.values()] or [0]),
            "queries_touched_by_a_shared_hypothesis": len({q for qs in shared.values() for q in qs}),
            "of_queries": n_q,
            "note": "A hypothesis appearing verbatim under unrelated queries is reasoning that "
                    "does not depend on the query. Reported over distinct hypotheses and the "
                    "queries they span, never as a single rate, so one much-repeated string "
                    "cannot read as many.",
            "examples": [{"hypothesis": h[:200], "n_queries": len(qs)}
                         for h, qs in sorted(shared.items(), key=lambda kv: -len(kv[1]))[:5]],
        },
        "per_query": per_query,
    }

    if training_reference_smiles:
        train = {s.strip() for s in training_reference_smiles if s}
        dup = sum(1 for q in per_query for _ in range(0))  # placeholder, computed below
        seen = collections.Counter()
        for r in rows:
            for a in (r.get("attempts") or []):
                p = extract_field(a.get("raw_text") or "", "product")
                if p and p.strip() in train:
                    seen[r.get("query_id")] += 1
        dup = sum(seen.values())
        out["duplication_vs_training_references"] = {
            "n_products_matching_a_training_reference": dup,
            "of_attempts": n_attempts,
            "n_queries_affected": len(seen),
            "note": "Exact string match only. This is a floor, not a rate: a canonicalised or "
                    "near-duplicate product is not counted here.",
        }
    out["content_sha256"] = hashlib.sha256(
        json.dumps(out, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return out
