"""Query construction for generation modes A, B and C (spec §4).

This module is the **leakage boundary**. Everything a model is allowed to see when generating is
assembled here and nowhere else, so there is exactly one place to audit and one place to test.

| mode | the model is given | tests |
|---|---|---|
| A | parent structure only | unconditioned recovery |
| B | parent + a curated design goal | goal-conditioned recovery |
| C | parent + goal + reviewed context (pocket, programme) | whether context helps |

Two spec rules are enforced mechanically rather than trusted:

1. **No publication text or source evidence as a modeling input.** Every quote field, measured
   value, endpoint, unit, direction and bibliographic field is refused by construction --
   ``build_query`` runs the field allowlist and raises on anything else. A goal string that is a
   verbatim quote from the paper is refused even when it was stored in an allowed field, because
   the rule is about what reaches the model, not about which column it came from.
2. **The goal must not encode the answer.** A curated goal naming the product, or restating the
   specific structural change, hands the model its target. ``check_goal_does_not_leak`` screens
   for the product key, product-identifying substrings and explicit change statements, and the
   query is refused rather than quietly downgraded.

Mode C context is a *reviewed* payload: pockets and programme cards only. It never carries the
paper, the episode narrative or anything derived from the recorded outcome.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


class Mode(str, Enum):
    A = "A"   # parent only
    B = "B"   # parent + curated goal
    C = "C"   # parent + goal + reviewed context


#: The ONLY fields that may reach a model. Anything else is refused.
ALLOWED_INPUT_FIELDS = frozenset({
    "parent_smiles", "parent_key", "query_id", "mode",
    "goal_text", "goal_class",                       # modes B/C, curated
    "hypothesis_text",                               # mode C: the supplied design hypothesis
    "pocket_id", "pocket_residues", "program_name",  # independent optional pocket axis
    "target_chembl_id",
})

#: Fields the harness sets itself. Supplying any of them through `context` is refused, not
#: merged: `payload.update(ctx)` previously let a caller pass context={'parent_smiles': 'CCC'} and
#: silently replace the molecule being evaluated, so a method could be scored against a parent
#: nobody scheduled. Identity is the harness's to set.
CORE_INPUT_FIELDS = frozenset({"parent_smiles", "parent_key", "query_id", "mode"})

#: Keys that may never appear ANYWHERE in the payload, including nested inside an allowed field.
#: The allowlist checks top-level keys only, so pocket_residues=[{'outcome_quote': ...}] passed
#: review while carrying source evidence straight to the model. Nesting is checked recursively.
NESTED_EVIDENCE_KEYS = frozenset({
    "outcome_quote", "evidence", "quote", "text", "paper_text", "abstract", "rationale",
    "rationale_text", "note", "interpretation", "product_smiles", "product_key", "answer",
    "value_before", "value_after", "observed_direction", "objective_met", "doi", "title",
})

#: Fields that must never appear, restated here so this module stands alone and a change to the
#: adapter cannot silently widen what generation sees.
REFUSED_INPUT_FIELDS = frozenset({
    "change_quote", "pair_evidence", "mechanism_quote", "comparison_quote",
    "objective_quote", "hypothesis_quote", "strategy_quote", "hypothesis_role_quote",
    "value_before", "value_after", "value_before_numeric", "value_after_numeric",
    "observed_direction", "desired_direction", "objective_met", "objective_met_basis",
    "fold_change", "outcome_note", "endpoint", "units", "paper_note", "episode_note",
    "pair_note", "title", "doi", "journal", "year", "table_ref", "table_id", "column",
    "figure_id", "figure_ref", "interpretation", "no_change_reason",
    "product_smiles", "product_key",                 # the answer itself
    "paper_text", "abstract", "rationale_text",
})


class LeakageRefusal(RuntimeError):
    """Raised when a query would hand the model something it must not see."""


# Phrasings that state the edit rather than the objective.
_CHANGE_PATTERNS = (
    r"\breplac(e|ing|ed)\b", r"\bsubstitut(e|ing|ed)\b", r"\bswap(ping|ped)?\b",
    r"\bintroduc(e|ing|ed)\s+(a|an|the)\b", r"\badd(ing|ed)?\s+(a|an|the)\s+\w+\s+group\b",
    r"\bconvert(ing|ed)?\s+the\b", r"\bchang(e|ing|ed)\s+the\s+\w+\s+to\b",
    r"\bfrom\s+\w+\s+to\s+\w+\b",
)


@dataclass
class GenerationQuery:
    query_id: str
    mode: Mode
    parent_smiles: str
    goal_text: Optional[str] = None
    goal_class: Optional[str] = None
    context: Dict[str, object] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def as_model_input(self) -> Dict[str, object]:
        """Exactly what the model receives. Nothing else may be passed alongside it."""
        d: Dict[str, object] = {
            "query_id": self.query_id,
            "mode": self.mode.value,
            "parent_smiles": self.parent_smiles,
        }
        if self.mode in (Mode.B, Mode.C):
            d["goal_text"] = self.goal_text
            d["goal_class"] = self.goal_class
        if self.mode is Mode.C:
            d.update(self.context)
        return d


def check_field_allowlist(payload: Dict[str, object]) -> None:
    """Refuse any field outside the allowlist (spec §2/§4)."""
    bad_refused = sorted(set(payload) & REFUSED_INPUT_FIELDS)
    if bad_refused:
        raise LeakageRefusal(
            f"refused fields would reach the model: {bad_refused}. "
            "Publication text, source evidence, measured outcomes and the product itself are "
            "never modeling inputs."
        )
    _assert_no_nested_evidence(payload)
    unknown = sorted(set(payload) - ALLOWED_INPUT_FIELDS)
    if unknown:
        raise LeakageRefusal(
            f"fields not on the generation allowlist: {unknown}. Add them to "
            "ALLOWED_INPUT_FIELDS deliberately, with review, or drop them."
        )


def check_goal_does_not_leak(
    goal_text: Optional[str],
    product_keys: Sequence[str] = (),
    quote_corpus: Sequence[str] = (),
) -> List[str]:
    """Screen a curated goal. Returns warnings; raises on an outright answer leak."""
    if not goal_text:
        return []
    warnings: List[str] = []
    g = goal_text.strip()
    low = g.lower()

    # 1. the product itself, as a key or as a parseable SMILES naming it
    for pk in product_keys:
        if pk and pk in g:
            raise LeakageRefusal("the curated goal contains the product structure")
    m = Chem.MolFromSmiles(g)
    if m is not None and m.GetNumHeavyAtoms() >= 6:
        raise LeakageRefusal("the curated goal is itself a molecular structure")

    # 2. a verbatim quote from the paper, however it was stored
    for q in quote_corpus:
        if q and len(q) > 24 and q.strip().lower() in low:
            raise LeakageRefusal(
                "the curated goal reproduces source evidence verbatim; goals must be curated "
                "statements of objective, not quotations"
            )

    # 3. a statement of the change rather than the objective
    for pat in _CHANGE_PATTERNS:
        if re.search(pat, low):
            warnings.append(
                f"goal states the edit rather than the objective (matched {pat!r}); "
                "this makes mode B easier than intended and must be reported"
            )
            break
    return warnings


def _assert_no_nested_evidence(obj, path="payload", depth=0):
    """Walk the payload and refuse evidence keys at ANY depth.

    A flat key check is not enough: an allowed field can be a list of dicts, and those dicts were
    never inspected. Depth is bounded because a model input that nests more than a few levels is
    not a reviewed field, whatever it is called.
    """
    if depth > 6:
        raise LeakageRefusal(
            f"{path}: nested deeper than 6 levels. A reviewed model input is not a deep tree.")
    if isinstance(obj, dict):
        bad = sorted(set(obj) & NESTED_EVIDENCE_KEYS)
        if bad:
            raise LeakageRefusal(
                f"{path}: nested evidence keys {bad} would reach the model. Source evidence is "
                f"never a modeling input, including inside an allowed field.")
        for k, v in obj.items():
            _assert_no_nested_evidence(v, f"{path}.{k}", depth + 1)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_no_nested_evidence(v, f"{path}[{i}]", depth + 1)


def build_query(
    query_id: str,
    parent_smiles: str,
    mode: Mode,
    goal_text: Optional[str] = None,
    goal_class: Optional[str] = None,
    context: Optional[Dict[str, object]] = None,
    product_keys: Sequence[str] = (),
    quote_corpus: Sequence[str] = (),
) -> GenerationQuery:
    """Assemble and validate one query. Raises ``LeakageRefusal`` rather than degrading."""
    if not parent_smiles or Chem.MolFromSmiles(parent_smiles) is None:
        raise ValueError(f"parent is not a valid structure: {parent_smiles!r}")

    if mode is Mode.A and (goal_text or context):
        raise LeakageRefusal("mode A is unconditioned: no goal and no context may be supplied")
    if mode in (Mode.B, Mode.C) and not goal_text:
        raise ValueError(f"mode {mode.value} requires a curated goal")
    if mode is Mode.C and not context:
        raise ValueError(
            "mode C requires reviewed context carrying the supplied design hypothesis")

    ctx = dict(context or {})
    overridden = sorted(set(ctx) & CORE_INPUT_FIELDS)
    if overridden:
        raise LeakageRefusal(
            f"context may not supply core inputs {overridden}: the harness sets the parent, the "
            f"query id and the mode. Supplying them through context would evaluate a different "
            f"molecule than the one scheduled.")
    if mode is not Mode.C and ctx:
        raise LeakageRefusal("context is only available in mode C")

    payload: Dict[str, object] = {"parent_smiles": parent_smiles, "query_id": query_id,
                                  "mode": mode.value}
    if goal_text:
        payload["goal_text"] = goal_text
    if goal_class:
        payload["goal_class"] = goal_class
    payload.update(ctx)
    check_field_allowlist(payload)

    warnings = check_goal_does_not_leak(goal_text, product_keys, quote_corpus)
    return GenerationQuery(
        query_id=query_id, mode=mode, parent_smiles=parent_smiles,
        goal_text=goal_text, goal_class=goal_class, context=ctx, warnings=warnings,
    )


def audit_queries(queries: Sequence[GenerationQuery]) -> dict:
    """Corpus-level audit, reported alongside any mode-B/C result."""
    by_mode: Dict[str, int] = {}
    for q in queries:
        by_mode[q.mode.value] = by_mode.get(q.mode.value, 0) + 1
    flagged = [q for q in queries if q.warnings]
    return {
        "n_queries": len(queries),
        "by_mode": by_mode,
        "n_goals_stating_the_edit": len(flagged),
        "pct_goals_stating_the_edit": (
            round(100 * len(flagged) / sum(1 for q in queries
                                           if q.mode in (Mode.B, Mode.C)), 2)
            if any(q.mode in (Mode.B, Mode.C) for q in queries) else None
        ),
        "examples": [q.query_id for q in flagged[:5]],
        "note": (
            "A goal that states the edit makes mode B easier than intended. These queries are "
            "retained and reported, not dropped: removing them would silently change the "
            "benchmark's difficulty."
        ),
    }


# ---------------------------------------------------------------------------
# Disclosure flags (approved 2026-12-23)
# ---------------------------------------------------------------------------
"""Exact quote mismatch is NOT evidence that a field is free of product disclosure.

A curated objective can paraphrase the published edit perfectly while sharing no verbatim span
with the source. So disclosure is flagged on two independent axes, per field, and kept separate:

* **edit_revealing** -- the text states the structural change (what to do), which makes a
  mode-B/C query easier than intended without necessarily naming the answer;
* **product_revealing** -- the text identifies the product itself (the answer), by structure,
  by compound label, or by a description specific enough to single it out.

Both are reported per field (objective, hypothesis, strategy) rather than collapsed, because a
leak in the hypothesis has different consequences from one in the objective. Nothing is dropped:
scoring supports the COMPLETE set and the LEAKAGE-CONTROLLED subset, and both denominators are
reported. These are screens, not adjudications -- they flag candidates for review and are
deliberately recall-oriented.
"""

_EDIT_REVEALING = _CHANGE_PATTERNS + (
    r"\b(methyl|ethyl|fluoro|chloro|bromo|nitro|amino|hydroxyl?|carboxyl?|cyano|trifluoromethyl)"
    r"\s+(group|substituent)\b",
    r"\bat\s+the\s+(para|meta|ortho|C\d|N\d|R\d)\b",
    r"\b(ring|linker|scaffold|warhead|side\s+chain)\s+(was|were|is|to\s+be)\s+\w+ed\b",
)

_PRODUCT_REVEALING = (
    r"\bcompound\s+\d+[a-z]?\b", r"\banalogue?\s+\d+[a-z]?\b", r"\bexample\s+\d+\b",
    r"\b(led|leading)\s+to\s+compound\b", r"\bgave\s+compound\b",
    r"\bresulting\s+in\s+\d+[a-z]?\b",
)


@dataclass
class DisclosureFlags:
    field: str
    edit_revealing: bool = False
    product_revealing: bool = False
    matched: List[str] = field(default_factory=list)

    @property
    def any_flag(self) -> bool:
        return self.edit_revealing or self.product_revealing


def flag_disclosure(text: Optional[str], field_name: str,
                    product_keys: Sequence[str] = ()) -> DisclosureFlags:
    """Screen one model-visible reasoning field. Recall-oriented: flags candidates for review."""
    f = DisclosureFlags(field=field_name)
    if not text:
        return f
    low = text.strip().lower()
    for pat in _EDIT_REVEALING:
        if re.search(pat, low):
            f.edit_revealing = True
            f.matched.append(f"edit:{pat}")
            break
    for pat in _PRODUCT_REVEALING:
        if re.search(pat, low):
            f.product_revealing = True
            f.matched.append(f"product:{pat}")
            break
    for pk in product_keys:
        if pk and pk in text:
            f.product_revealing = True
            f.matched.append("product:exact_structure")
            break
    return f


def screen_query_fields(fields: Dict[str, Optional[str]],
                        product_keys: Sequence[str] = ()) -> Dict[str, DisclosureFlags]:
    """Screen objective / hypothesis / strategy separately (never collapsed)."""
    return {name: flag_disclosure(txt, name, product_keys) for name, txt in fields.items()}


def leakage_controlled_subset(screened: Dict[str, Dict[str, DisclosureFlags]],
                              exclude_edit: bool = True,
                              exclude_product: bool = True) -> List[str]:
    """Query ids surviving the chosen controls. The COMPLETE set is always reported beside it."""
    out = []
    for qid, flags in screened.items():
        bad = any((exclude_edit and f.edit_revealing) or
                  (exclude_product and f.product_revealing) for f in flags.values())
        if not bad:
            out.append(qid)
    return sorted(out)


def disclosure_report(screened: Dict[str, Dict[str, DisclosureFlags]]) -> dict:
    n = len(screened)
    per_field: Dict[str, Dict[str, int]] = {}
    for flags in screened.values():
        for name, f in flags.items():
            d = per_field.setdefault(name, {"edit_revealing": 0, "product_revealing": 0})
            d["edit_revealing"] += int(f.edit_revealing)
            d["product_revealing"] += int(f.product_revealing)
    controlled = leakage_controlled_subset(screened)
    return {
        "n_queries_complete": n,
        "per_field": per_field,
        "n_leakage_controlled": len(controlled),
        "pct_retained": round(100 * len(controlled) / n, 2) if n else None,
        "note": (
            "A screen, not an adjudication: these flags are recall-oriented and mark candidates "
            "for review. Exact quote mismatch alone does not establish semantic absence of "
            "product disclosure. Report results on the complete set AND this subset, with both "
            "denominators."
        ),
    }
