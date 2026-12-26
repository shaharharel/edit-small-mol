"""Where in a completion did the accepted molecule come from?

A permissive recovery tier can credit a molecule the model named while REASONING about what not
to make. `tier3_sole_candidate` guards the obvious form of this -- it refuses with
`ambiguous_multiple_candidates` when more than one molecule is parseable, so it never chooses
between a product and an incidental mention. But a sharper case survives that guard:

    when a completion is TRUNCATED before its product block, the only parseable molecule in the
    text can be one named in the hypothesis prose, and then tier3 accepts it as the sole
    candidate without anything being wrong from the parser's point of view.

This is not hypothetical. On the frozen M0-HSY arm 93.3% of attempts end with an unclosed tag,
and measuring where each accepted molecule sits found **one of eleven reference hits came only
from a <hypothesis> block** -- the model named the reference compound while reasoning, was
truncated before emitting a product, and scored. That is not a design success.

So a permissive count must be reported WITH its attribution, and the two must be reported
symmetrically across frozen and trained arms: a permissive number that is generous to the frozen
control and strict with the trained arms is a flattering comparison, not a fair one.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from ..baselines.lm.parsing import _candidate_spans, _canonical, _parseable

#: The contract's blocks. `product` is the intended answer; the others are reasoning.
ANSWER_BLOCK = "product"
REASONING_BLOCKS = ("hypothesis", "strategy")
NO_BLOCK = "before_any_tag"

_TAG = re.compile(r"<\s*(/?)\s*(product|hypothesis|strategy)\s*>", re.I)


def block_at(text: str, pos: int) -> str:
    """Which contract block is open at `pos`. Closing tags close it, so text after
    </hypothesis> and before <product> is attributed to neither."""
    cur = None
    for m in _TAG.finditer(text):
        if m.start() >= pos:
            break
        cur = None if m.group(1) else m.group(2).lower()
    return cur or NO_BLOCK


def locate(text: str, smiles_raw: str) -> Optional[str]:
    """The block holding `smiles_raw`, or None when it cannot be located.

    None is returned rather than a default: an unlocatable molecule is a limit of this
    instrument, and counting it as an answer or as reasoning would both be inventions.
    """
    if not text or not smiles_raw:
        return None
    canon = _canonical(smiles_raw)[0]
    if not canon:
        return None
    if smiles_raw in text:
        return block_at(text, text.index(smiles_raw))
    for raw, c in _parseable(_candidate_spans(text)):
        if c == canon and raw in text:
            return block_at(text, text.index(raw))
    return None


def attribute(pairs: Sequence[Tuple[str, str]]) -> Dict[str, int]:
    """Count (raw_text, accepted_smiles) pairs by the block the molecule came from."""
    out: Dict[str, int] = {ANSWER_BLOCK: 0, NO_BLOCK: 0, "unlocatable": 0}
    for b in REASONING_BLOCKS:
        out[b] = 0
    for text, smiles in pairs:
        w = locate(text, smiles)
        out["unlocatable" if w is None else w] += 1
    return out


def hits_by_attribution(records: Sequence[dict], references: Dict[str, set]) -> dict:
    """Per-query reference hits split by where the hitting molecule sat.

    `records` need `query_id`, `raw_text` and `smiles_raw`. Returns both counts, because
    the permissive number is not wrong -- it is just not attributable, and dropping it would
    hide the size of the correction.
    """
    product_q, reasoning_q, all_q = set(), set(), set()
    for r in records:
        canon = _canonical(r.get("smiles_raw") or "")[0]
        if not canon or canon not in references.get(r["query_id"], set()):
            continue
        all_q.add(r["query_id"])
        w = locate(r.get("raw_text") or "", r.get("smiles_raw") or "")
        if w == ANSWER_BLOCK:
            product_q.add(r["query_id"])
        elif w in REASONING_BLOCKS:
            reasoning_q.add(r["query_id"])
    only_reasoning = sorted(reasoning_q - product_q)
    return {
        "hit_queries_any_block": len(all_q),
        "hit_queries_product_block": len(product_q),
        "hit_queries_only_from_reasoning": only_reasoning,
        "n_only_from_reasoning": len(only_reasoning),
        "note": ("hit_queries_product_block is the defensible figure. A query appearing only in "
                 "hit_queries_only_from_reasoning scored on a molecule the model named while "
                 "reasoning, with no product emitted -- usually because the completion was "
                 "truncated before the product block. Both are reported so the size of the "
                 "correction is visible rather than hidden."),
    }
