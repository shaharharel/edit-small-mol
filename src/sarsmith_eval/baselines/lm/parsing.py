"""Turning a generation into at most one molecule, or into an honest failure.

The hard part is not extracting a SMILES. It is extracting a SMILES **without quietly rewarding
the model for output it did not actually commit to**. Two temptations, both of which inflate a
baseline and both of which are refused here:

* **Scanning the text for anything that parses.** A model that rambles through six candidate
  structures and never answers gets credited with whichever one happens to be right. That is
  retrospective selection with extra steps, and it awards six draws against a budget of one. A
  generation carrying several unmarked candidates is therefore ``invalid`` with the reason
  ``ambiguous_multiple_candidates``, not a lucky hit.
* **Retrying until the format is right.** Format compliance is part of what is being measured.
  An attempt whose output cannot be parsed is spent.

The opposite error is just as real and is why the parse is tiered rather than strict: a model that
puts the right molecule in a code fence instead of after the marker has done the chemistry and
failed the formatting, and scoring that as a chemistry failure understates it. So the parse falls
back in a fixed, declared order and RECORDS WHICH TIER FIRED. The tier distribution is reported
with every result, because "40% of this method's hits needed tier 3" is a fact about the
comparison, not an implementation detail.

    tier 1  the PRODUCT: marker                         -- the asked-for format
    tier 2  a fenced code block holding exactly one SMILES
    tier 3  the whole text holds exactly ONE SMILES-like candidate, nothing to choose between

There is no tier 4. If tiers 1-3 all fail the attempt is spent.

A NOTE ON ``<think>`` BLOCKS. Qwen3 emits them even with thinking disabled in some configurations.
They are stripped before parsing and their presence is recorded, because a candidate mentioned
inside the reasoning and then abandoned is not an answer.

DEMOTED 2026-12-26: ``allow_tier3=False`` ("eval_strict") is a DIAGNOSTIC FOR LM BASELINES ONLY
and must not be used to score or rank a tag-contract arm.

It accepts a TEXT marker of the LM-baseline output format and never inspects the ``<product>``
tag, so it returns ~0 for any tag-contract arm whatever that arm does. Measured on M1 step27,
2,300 attempts::

    raw_text contains a CLOSED <product>...</product>   2289   99.5%
    accepted by eval_strict   (allow_tier3=False)          0    0.0%   tiers {'none': 2300}
    accepted by eval_permissive (allow_tier3=True)      2137   92.9%

An arm that closes its product tag on 99.5% of attempts scores EXACTLY ZERO under it. A metric a
compliant arm fails is not a strict metric, it is the wrong instrument, and its zero carries no
information about the arm -- the "cannot distinguish nothing-was-scored from the-molecules-were-
poor" object, this time inside a parser.

Historical values computed under it are PRESERVED with this incompatibility stated beside them
(M0-HSY's contract_strict 0/46 says nothing about M0-HSY). The behaviour is deliberately
UNCHANGED: altering it now, after seeing its effect on the arms' scores, would be tuning a parser
to a result.

For a tag-contract arm use the inference parser's own verdict ("contract") or sole-candidate
recovery ("permissive"), and name the policy in the same cell as any number.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .prompts import ANSWER_MARKER, STRATEGY_MARKER

#: Parse outcome -> the status written on the prediction row. The prediction contract allows
#: exactly {ok, invalid, refused, error, timeout, empty}; the finer-grained reason is kept beside
#: it in the raw log, never folded into the status.
STATUS_OK = "ok"
STATUS_INVALID = "invalid"
STATUS_REFUSED = "refused"
STATUS_EMPTY = "empty"
STATUS_ERROR = "error"

TIER_MARKER = "tier1_marker"
TIER_FENCE = "tier2_code_fence"
TIER_SOLE = "tier3_sole_candidate"
TIER_NONE = "none"

#: Phrasings a chat model uses when it declines. Matched only when no candidate was found, so a
#: model that hedges and then answers is not scored as a refusal.
_REFUSAL_PATTERNS = (
    r"\bi (?:can(?:not|'t)|am unable to|won't)\b",
    r"\bas an ai\b",
    r"\bi'?m not able to\b",
    r"\bi do not have enough information\b",
    r"\bcannot provide\b",
    r"\bi must decline\b",
)

#: What could be a SMILES. Deliberately permissive: the RDKit parse decides, not this regex. Its
#: only job is to find candidate spans, and a span this rejects can never be scored, so being too
#: strict here would silently mark real answers unparseable.
_CANDIDATE = re.compile(r"[A-Za-z0-9@+\-\[\]\(\)=#\\/%\.\*]{4,}")

#: Words that look like SMILES to the regex above and never are. Without this, a sentence of
#: prose yields a dozen "candidates" and every generation is ambiguous.
#:
#: A DECLARED LIMITATION OF THE FALLBACK TIERS. Together with the 4-character minimum above,
#: this filter cannot see a purely alphabetic answer -- "CCO", "CCN" -- as a candidate. It is
#: kept that way on purpose: dropping the filter makes "I", "As", "No", "In" and "At" into
#: candidates, and "I cannot help" then becomes a generation with a candidate in it, which turns
#: a refusal into an ambiguous answer. The restriction applies ONLY to tiers 2 and 3; tier 1
#: reads the token after the marker directly and tier 2 falls back to the whole fence body, so an
#: answer in either asked-for format is unaffected whatever its length.
_NOT_SMILES = re.compile(
    r"^(?:[A-Za-z]+(?:-[A-Za-z]+)*|\d+(?:\.\d+)?|smiles|product|strategy|answer|molecule|none)$",
    re.IGNORECASE,
)


@dataclass
class ParsedGeneration:
    """One generation, parsed. Carries the reason even when it succeeded."""

    status: str
    smiles: Optional[str] = None             # canonical, only when status == ok
    smiles_raw: Optional[str] = None         # exactly what the model wrote
    tier: str = TIER_NONE
    reason: str = ""
    strategy: Optional[str] = None
    had_think_block: bool = False
    n_candidates_seen: int = 0

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK


def strip_think(text: str) -> Tuple[str, bool]:
    """Remove <think>...</think>, reporting whether there was one.

    An unterminated <think> (the token budget ran out mid-thought) removes everything after it:
    there is no answer in an unfinished thought, and keeping the fragment would let a candidate
    the model was still weighing be read as its answer.
    """
    had = "<think>" in text
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.DOTALL)
    if "<think>" in text:
        text = text.split("<think>")[0]
    return text, had


def _canonical(smi: str) -> Tuple[Optional[str], str]:
    """Canonicalise, or say why not. A dummy atom is refused: it is not a molecule."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    smi = smi.strip().strip('.,;"\'`')
    if not smi:
        return None, "empty_candidate"
    if "*" in smi:
        return None, "contains_dummy_atom"
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None, "rdkit_unparseable"
    if mol.GetNumHeavyAtoms() == 0:
        return None, "no_heavy_atoms"
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        return None, f"sanitize_failed:{type(exc).__name__}"
    out = Chem.MolToSmiles(mol, isomericSmiles=True)
    if not out:
        return None, "canonicalisation_empty"
    return out, ""


def _candidate_spans(text: str) -> List[str]:
    """Every token that could be a SMILES, deduplicated, in order of appearance."""
    seen, out = set(), []
    for m in _CANDIDATE.finditer(text):
        tok = m.group(0).strip('.,;')
        if len(tok) < 4 or _NOT_SMILES.match(tok):
            continue
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def _parseable(tokens: List[str]) -> List[Tuple[str, str]]:
    out = []
    for t in tokens:
        c, _ = _canonical(t)
        if c:
            out.append((t, c))
    return out


def parse_generation(text: Optional[str], *, allow_tier3: bool = True) -> ParsedGeneration:
    """Parse one generation into at most one molecule.

    ``allow_tier3`` exists so the sole-candidate fallback can be switched off and the result
    recomputed under the strict reading. Both numbers are reportable; the default is on, and
    which one a table used is recorded with it.
    """
    if text is None or not text.strip():
        return ParsedGeneration(status=STATUS_EMPTY, reason="no text generated")

    body, had_think = strip_think(text)
    if not body.strip():
        return ParsedGeneration(status=STATUS_EMPTY, had_think_block=had_think,
                                reason="generation was entirely an unterminated think block")

    strategy = None
    m = re.search(rf"{re.escape(STRATEGY_MARKER)}\s*(.+)", body, flags=re.IGNORECASE)
    if m:
        strategy = m.group(1).strip().split("\n")[0][:600] or None

    # ---- tier 1: the marker we asked for.
    #
    # CASE-INSENSITIVE, corrected 2026-12-25, and the measurement is the argument. The prompt
    # asks for `PRODUCT: <SMILES>`; the marker was matched case-SENSITIVELY. Measured on 500
    # real DrugAssist attempts: of the 100 accepted rows that fell through to the tier-3
    # fallback, NINETY-FOUR carried the field and differed from the asked-for spelling only in
    # case -- `Product:` 92 times and `product:` twice. Only SIX genuinely had no product
    # marker at all.
    #
    # So the fallback rate was reporting our own regex, not the model's instruction-following:
    # 26.5% of accepted rows "needed the fallback", while real format non-compliance among
    # accepted rows is 6 of 378, i.e. 1.6%. The prompt never said the case was load-bearing,
    # and nothing downstream depends on it.
    #
    # This CANNOT perturb either scored stream: every row of e2e_rules (4,800) and
    # e2e_mol2mol_v7 (2,400) carries `parse_tier: None` and was never marker-parsed, so the
    # replayed 10 / 8 / 4 is untouched.
    #
    # It DOES change acceptance on a marker-bearing stream, and by more than relabelling. On the
    # same 500 attempts: tier1 356 -> 489, tier3 100 -> 6, none 44 -> 5, and `ok` 378 -> 398.
    # The twenty extra accepts are rows the case-sensitive path rejected OUTRIGHT: the marker
    # was missed, and tier 3 then refused them because it requires a SOLE candidate and the
    # surrounding prose offered more than one. So the old behaviour was not merely mislabelling
    # compliant answers, it was discarding twenty valid products and understating validity.
    # (An earlier draft of this comment claimed acceptance was unchanged. It was wrong, and the
    # measurement above is why the claim is stated with numbers now.)
    #
    # THE GENERAL LESSON, which is the least obvious part of the mechanism: neither rule was
    # wrong on its own. Matching the marker exactly is defensible. Requiring tier 3 to see a
    # SOLE candidate is defensible, and deliberately so -- choosing among several would be the
    # selection this module refuses. The twenty lost products came from the two COMPOSING: a
    # missed marker demotes the row to the fallback, and the prose that the missed marker left
    # behind is precisely the text that offers more than one candidate, so the fallback then
    # refuses it. Two strict rules produced a third failure neither intended, and the failure is
    # invisible from either rule's own tests. (Observed by infer-owner, 2026-12-25, who found
    # the same defect class in the model-side tag parser.)
    marker_hits = re.findall(rf"{re.escape(ANSWER_MARKER)}\s*(.*)", body, flags=re.IGNORECASE)
    if marker_hits:
        if len({h.strip() for h in marker_hits if h.strip()}) > 1:
            # Several differing PRODUCT: lines. Choosing one would be selection.
            return ParsedGeneration(
                status=STATUS_INVALID, tier=TIER_MARKER, strategy=strategy,
                had_think_block=had_think, n_candidates_seen=len(marker_hits),
                reason="ambiguous_multiple_marked_products")
        line = marker_hits[0].strip()
        # The model may wrap its answer in backticks or append a comment.
        line = line.strip('`').split()[0] if line.strip('`').split() else ""
        canon, why = _canonical(line)
        if canon:
            return ParsedGeneration(status=STATUS_OK, smiles=canon, smiles_raw=line,
                                    tier=TIER_MARKER, strategy=strategy,
                                    had_think_block=had_think, n_candidates_seen=1)
        # The marker was there and what followed is not a molecule. That is a real failure of
        # this attempt -- it is NOT an invitation to go looking elsewhere in the text for
        # something better, which is exactly the selection this module refuses.
        return ParsedGeneration(status=STATUS_INVALID, smiles_raw=line, tier=TIER_MARKER,
                                strategy=strategy, had_think_block=had_think,
                                n_candidates_seen=1,
                                reason=f"marker_present_but_unusable:{why or 'empty'}")

    # ---- tier 2: a fenced block holding exactly one molecule.
    fences = re.findall(r"```[a-zA-Z]*\s*(.*?)```", body, flags=re.DOTALL)
    for f in fences:
        toks = _parseable(_candidate_spans(f))
        if len(toks) == 1:
            raw, canon = toks[0]
            return ParsedGeneration(status=STATUS_OK, smiles=canon, smiles_raw=raw,
                                    tier=TIER_FENCE, strategy=strategy,
                                    had_think_block=had_think, n_candidates_seen=1)
        if not toks:
            # The span regex cannot see a short, purely alphabetic answer (see _NOT_SMILES). A
            # fence holding one line and nothing else is unambiguous regardless, so the body
            # itself is tried. Still at most ONE molecule: a multi-line fence is not read.
            body_only = f.strip()
            if body_only and "\n" not in body_only:
                canon, _ = _canonical(body_only)
                if canon:
                    return ParsedGeneration(status=STATUS_OK, smiles=canon,
                                            smiles_raw=body_only, tier=TIER_FENCE,
                                            strategy=strategy, had_think_block=had_think,
                                            n_candidates_seen=1)

    # ---- refusal, checked only now: a model that hedges and then answers is not a refusal.
    low = body.lower()
    all_parseable = _parseable(_candidate_spans(body))
    if not all_parseable and any(re.search(p, low) for p in _REFUSAL_PATTERNS):
        return ParsedGeneration(status=STATUS_REFUSED, strategy=strategy,
                                had_think_block=had_think, reason="model declined")

    # ---- tier 3: exactly one candidate in the whole text, so there is nothing to choose.
    if not all_parseable:
        return ParsedGeneration(status=STATUS_INVALID, strategy=strategy,
                                had_think_block=had_think, n_candidates_seen=0,
                                reason="no_parseable_candidate")
    if len(all_parseable) > 1:
        return ParsedGeneration(
            status=STATUS_INVALID, strategy=strategy, had_think_block=had_think,
            n_candidates_seen=len(all_parseable),
            reason="ambiguous_multiple_candidates")
    if not allow_tier3:
        return ParsedGeneration(status=STATUS_INVALID, strategy=strategy,
                                had_think_block=had_think, n_candidates_seen=1,
                                reason="sole_candidate_rejected_strict_mode")
    raw, canon = all_parseable[0]
    return ParsedGeneration(status=STATUS_OK, smiles=canon, smiles_raw=raw, tier=TIER_SOLE,
                            strategy=strategy, had_think_block=had_think, n_candidates_seen=1)


def tier_distribution(parsed) -> dict:
    """How often each tier fired. Reported with every result, never summarised away."""
    out = {TIER_MARKER: 0, TIER_FENCE: 0, TIER_SOLE: 0, TIER_NONE: 0}
    for p in parsed:
        out[p.tier if p.tier in out else TIER_NONE] += 1
    total_ok = sum(1 for p in parsed if p.ok)
    return {
        "by_tier": out,
        "n_ok": total_ok,
        "pct_of_ok_needing_fallback": (
            round(100 * sum(1 for p in parsed if p.ok and p.tier != TIER_MARKER) / total_ok, 2)
            if total_ok else None),
        "note": ("A high fallback share means the method failed the asked-for format while doing "
                 "the chemistry; it is a property of the comparison and is reported, not fixed "
                 "by loosening the parse."),
    }


def parse_benchmark_product(text: Optional[str], *, allow_tier3: bool = True) -> ParsedGeneration:
    """12K v1. Explicit product tags and PRODUCT markers share the tier-1 path.

    Remove reasoning before attempting sole-candidate recovery. Historical streams
    retain parse_generation. An unclosed product consumes its slot.
    """
    body,thought = strip_think(text or "")
    body = re.sub(r"<(hypothesis|strategy)>.*?(?:</\1>|$)", "", body, flags=re.I|re.S)
    tags = re.findall(r"<product>(.*?)</product>", body, flags=re.I|re.S)
    if re.search(r"</?product>",body,re.I):
        remaining=re.sub(r"<product>.*?</product>", "", body, flags=re.I|re.S)
        if len(tags)!=1 or re.search(r"</?product>|\bproduct\s*:",remaining,re.I):
            return ParsedGeneration(status=STATUS_INVALID,reason="ambiguous_or_incomplete_product",had_think_block=thought)
        token=tags[0].strip()
        if len(token.split())!=1:
            return ParsedGeneration(status=STATUS_INVALID,reason="malformed_product_field",had_think_block=thought)
        body="PRODUCT: "+token
    return parse_generation(body,allow_tier3=allow_tier3)
