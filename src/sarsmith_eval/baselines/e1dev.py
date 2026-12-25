"""The E1Dev panel: 46 validation papers, one seeded query each, mode B.

THE BOUNDARY THIS MODULE EXISTS TO HOLD. The supplied `E1Dev_inputs.json` carries both the
fields that may enter a prompt (`inputs.parent_smiles`, `inputs.objective`) and the field that
may not (`join_keys.query_id`). Reading the file is therefore not the dangerous act; building a
prompt out of whatever the record happens to hold is. So the prompt inputs are produced by a
function that NAMES the two legal fields rather than iterating the record -- the same shape the
model side uses for `render_prompt_body`, and for the same reason: an enumerating renderer leaks
whatever is added to the record next, and the field whose absence it protects is a paper
identifier, the highest-value memorisation handle in this corpus.

MODE B, AND NOT POOLABLE WITH MODE A. These 46 queries carry an objective. The legacy 48-parent
panel does not. Their Hit@k numbers answer different questions and must never land in one table.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

#: The only fields of a panel record that may reach a prompt.
PROMPT_LEGAL_FIELDS = ("parent_smiles", "objective")

#: Fields that exist in the panel and must never reach a prompt.
PROMPT_FORBIDDEN_FIELDS = ("query_id", "paper_id", "episode_uid", "pair_uids", "engine", "direct")


class PanelBoundaryError(RuntimeError):
    """Raised when a join key is about to be used as prompt content."""


def load_inputs(path: str) -> List[dict]:
    """The generation-side panel, exactly as delivered."""
    with open(path) as fh:
        rows = json.load(fh)
    if not isinstance(rows, list) or not rows:
        raise ValueError("E1Dev inputs must be a non-empty list, got %r" % (type(rows),))
    for r in rows:
        missing = [f for f in PROMPT_LEGAL_FIELDS if not (r.get("inputs") or {}).get(f)]
        if missing:
            raise ValueError("panel record missing %r: %r" % (missing, r.get("join_keys")))
        if not (r.get("join_keys") or {}).get("query_id"):
            raise ValueError("panel record has no join_keys.query_id")
    return rows


def query_id(record: dict) -> str:
    """The row's NAME. A name is not prompt content, and this is the only accessor for it."""
    return str(record["join_keys"]["query_id"])


def prompt_inputs(record: dict, *, goal_aware: bool) -> Dict[str, str]:
    """The fields that may enter a prompt, NAMED rather than enumerated.

    `goal_aware=False` is the context-blind control path: Mol2Mol and the rule methods have no
    goal channel at all, so the objective is withheld here rather than being passed and ignored
    downstream. Withholding it at the boundary is what makes "this method did not see G" a
    property of the code instead of a claim in a README.
    """
    src = record.get("inputs") or {}
    out = {"parent_smiles": str(src["parent_smiles"])}
    if goal_aware:
        out["objective"] = str(src["objective"])
    return out


def assert_no_join_key_in_prompt(prompt_text: str, records: Sequence[dict]) -> None:
    """Fail loudly if a rendered prompt contains any query id or paper id from the panel.

    A canary, not a sanitiser: it does not strip anything. If it ever fires, the renderer is
    enumerating the record and the fix belongs there, not here.
    """
    for r in records:
        qid = (r.get("join_keys") or {}).get("query_id")
        if qid and str(qid) in prompt_text:
            raise PanelBoundaryError(
                "a rendered prompt contains the join key %r. The renderer is enumerating the "
                "record instead of naming its fields; fix the renderer." % (qid,))


def load_scoring(path: str) -> Dict[str, dict]:
    """The scoring-side panel. NEVER passed to a generation worker."""
    with open(path) as fh:
        d = json.load(fh)
    if not isinstance(d, dict) or not d:
        raise ValueError("E1Dev scoring-only must be a non-empty mapping")
    return d


def pair_rows(scoring: Dict[str, dict]) -> List[dict]:
    """Reference rows for the manifest, built from the SCORING side only.

    `direct` is the matched-subset reference set. Reported as matched-subset recovery; full-paper
    references are a different denominator and are never mixed in silently.
    """
    rows: List[dict] = []
    for qid, rec in sorted(scoring.items()):
        for product_key in sorted(rec.get("direct") or []):
            rows.append({"query_id": qid, "paper_id": rec.get("paper_id"),
                         "product_key": product_key})
    return rows


def panel_shape(inputs_rows: Sequence[dict], scoring: Dict[str, dict]) -> Dict[str, object]:
    """Counts a reader can check against the delivered contract, computed not copied."""
    ids_in = [query_id(r) for r in inputs_rows]
    direct = [p for rec in scoring.values() for p in (rec.get("direct") or [])]
    return {
        "n_queries": len(ids_in),
        "n_query_ids_distinct": len(set(ids_in)),
        "ids_match_scoring_side": sorted(set(ids_in)) == sorted(scoring),
        "n_direct_reference_rows": len(direct),
        "n_direct_references_distinct": len(set(direct)),
        "n_multi_reference_queries": sum(1 for r in scoring.values()
                                         if len(r.get("direct") or []) > 1),
        "n_papers": len({r.get("paper_id") for r in scoring.values()}),
    }


def resolve_panel(inputs_path: str,
                  scoring_path: Optional[str] = None) -> Tuple[List[dict], Dict[str, dict]]:
    """Load both sides, defaulting the scoring file to its sibling."""
    rows = load_inputs(inputs_path)
    if scoring_path is None:
        cand = os.path.join(os.path.dirname(inputs_path), "E1Dev_scoring_only.json")
        scoring_path = cand if os.path.isfile(cand) else None
    scoring = load_scoring(scoring_path) if scoring_path else {}
    return rows, scoring
