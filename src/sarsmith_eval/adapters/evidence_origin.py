"""Evidence origin: recovering figure-borne data from a two-valued frozen field.

THE PROBLEM. The v9 extraction contract fixes ``PAIR_SOURCE = {'prose', 'table'}``. There is no
'figure' value, so an extractor reading a potency off a plot had two choices: call it a table (it
is not one) or call it prose (it is not that either) and name the figure in the free-text
reference. They chose prose, correctly and consistently. On the authoritative v9.3 reference that
affects 178 pairs whose evidence reference names a figure and no table -- one paper
(``doc_122509``) contributes 36 of them and ``doc_72217`` 31, i.e. an entire SAR series read off
figures. A further 323 prose pairs cite a figure alongside a table.

A downstream consumer that reads ``pair_source`` alone sees those as prose assertions, which is
the one thing they are not: a value read off a published figure has a located, checkable source,
and its precision is bounded by the plot rather than by somebody's sentence. Treating it as prose
either discards it or over-trusts it, depending on the filter.

THE CONSTRAINT. **The extraction contract is FROZEN.** This module does not change it, does not
add a 'figure' value to ``PAIR_SOURCE``, and does not mutate a single submission. It is a
DOWNSTREAM derivation: it reads the submitted fields and adds ``evidence_origin`` alongside them,
carrying ``pair_source`` through unchanged so the original record is always recoverable and any
disagreement between the two is visible rather than resolved.

WHAT IT DOES NOT CLAIM. The derivation is a reading of the reference TEXT, not a re-extraction.
It says "this pair's evidence reference names a figure", which is a fact about the submission; it
does not say the value is right, that the figure was read correctly, or that an extractor who
wrote nothing had no figure. ``evidence_origin_basis`` records the exact substring the decision
rests on so a reviewer can check the call rather than trust it, and an absent reference yields the
declared ``pair_source`` unchanged -- never a guess.
"""
from __future__ import annotations

import re
from typing import Dict, List, Mapping, Optional, Sequence

#: Derived values. 'prose' and 'table' mirror the frozen contract; the other two are the
#: distinction the contract cannot express.
ORIGIN_PROSE = "prose"
ORIGIN_TABLE = "table"
ORIGIN_FIGURE = "figure"
ORIGIN_FIGURE_AND_TABLE = "figure_and_table"
ORIGIN_UNKNOWN = "unknown"
EVIDENCE_ORIGINS = (ORIGIN_PROSE, ORIGIN_TABLE, ORIGIN_FIGURE, ORIGIN_FIGURE_AND_TABLE,
                    ORIGIN_UNKNOWN)

#: The free-text fields that may name where a pair's evidence was read, in precedence order.
#: Established from the authoritative tables rather than from one example: ``table_ref`` carries
#: the reference on 90,807 of 91,073 pairs that have one, ``figure_scope`` on 193.
REFERENCE_FIELDS = ("table_ref", "figure_scope", "pair_evidence_ref")

#: A figure citation. Requires a word boundary and the word itself, so "configuration" and
#: "fig. " in an unrelated sentence do not both match the same way: 'fig' must start a word and be
#: followed by end-of-word, a dot, or the rest of 'figure'/'figures'.
_FIGURE_RE = re.compile(r"\bfig(?:s?\.|ures?|s)?\b", re.IGNORECASE)
#: A table citation. 'Scheme' and 'Chart' are deliberately NOT tables: a scheme is a synthetic
#: route and a chart is a structure panel, and calling either a table would assert a tabulated
#: measurement that may not exist.
_TABLE_RE = re.compile(r"\btables?\b", re.IGNORECASE)


def _references(row: Mapping) -> List[str]:
    out = []
    for f in REFERENCE_FIELDS:
        v = row.get(f)
        if v is None:
            continue
        s = str(v).strip()
        if s and s.lower() not in ("none", "nan", ""):
            out.append(s)
    return out


def derive_evidence_origin(row: Mapping) -> Dict[str, object]:
    """Derive the evidence origin for one pair row. Never mutates the row.

    Returns ``pair_source`` (carried through verbatim), ``evidence_origin``,
    ``evidence_origin_basis`` (the substring the call rests on) and
    ``evidence_origin_differs_from_pair_source``, which is the flag a reviewer actually wants:
    it marks the rows where the frozen field and the derived one disagree, which is exactly the
    population the schema limitation created.
    """
    declared = row.get("pair_source")
    declared = None if declared is None else str(declared)
    refs = _references(row)
    joined = "; ".join(refs)
    fig = [m.group(0) for r in refs for m in _FIGURE_RE.finditer(r)]
    tab = [m.group(0) for r in refs for m in _TABLE_RE.finditer(r)]

    if fig and (tab or declared == ORIGIN_TABLE):
        origin = ORIGIN_FIGURE_AND_TABLE
    elif fig:
        origin = ORIGIN_FIGURE
    elif declared in (ORIGIN_PROSE, ORIGIN_TABLE):
        origin = declared
    else:
        origin = ORIGIN_UNKNOWN

    if fig:
        # The basis is the whole citation, not just the matched word: "Figure 3C" is checkable,
        # "Figure" is not.
        basis = joined
    elif refs:
        basis = joined
    else:
        basis = f"no evidence reference recorded; pair_source={declared!r} carried through"

    return {
        "pair_source": declared,
        "evidence_origin": origin,
        "evidence_origin_basis": basis,
        "evidence_origin_differs_from_pair_source": bool(
            declared in (ORIGIN_PROSE, ORIGIN_TABLE) and origin != declared),
    }


def annotate_evidence_origin(df, inplace: bool = False):
    """Add the derived columns to a pairs DataFrame, leaving every submitted column alone.

    Returns a copy by default: a derivation that edits its input in place is one refactor away
    from being mistaken for the extraction itself, and this module's entire premise is that the
    submission is not touched.
    """
    out = df if inplace else df.copy()
    derived = [derive_evidence_origin(r) for r in out.to_dict("records")]
    for col in ("evidence_origin", "evidence_origin_basis",
                "evidence_origin_differs_from_pair_source"):
        out[col] = [d[col] for d in derived]
    if "pair_source" in df.columns:
        # Asserted, not assumed: the whole guarantee of this module is that the frozen field is
        # carried through untouched, and a guarantee nothing checks is a comment.
        if not (out["pair_source"].fillna("").astype(str)
                == df["pair_source"].fillna("").astype(str)).all():
            raise AssertionError(
                "pair_source changed while deriving evidence_origin; the extraction contract is "
                "frozen and this derivation must never rewrite a submitted field.")
    return out


def origin_coverage(rows: Sequence[Mapping]) -> Dict[str, object]:
    """Counts per derived origin, with the disagreement population stated separately."""
    counts: Dict[str, int] = {o: 0 for o in EVIDENCE_ORIGINS}
    differs = 0
    by_paper: Dict[Optional[str], int] = {}
    for r in rows:
        d = derive_evidence_origin(r)
        counts[str(d["evidence_origin"])] += 1
        if d["evidence_origin_differs_from_pair_source"]:
            differs += 1
            pid = r.get("paper_id")
            by_paper[pid] = by_paper.get(pid, 0) + 1
    return {
        "n_rows": len(rows),
        "by_origin": counts,
        "n_differs_from_pair_source": differs,
        "papers_most_affected": sorted(by_paper.items(), key=lambda kv: (-kv[1], str(kv[0])))[:10],
        "note": ("evidence_origin is DERIVED downstream from the submitted reference text. "
                 "pair_source is carried through unchanged; the frozen extraction contract still "
                 "has no 'figure' value and is not modified here."),
    }
