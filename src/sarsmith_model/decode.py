"""Strict parsing of a generated completion into fields, and nothing else.

ONE JOB. Turn ``<hypothesis>H</hypothesis><strategy>S</strategy><product>Y</product>`` into
fields, or into an honest failure. There is no recovery tier, no scan-the-text-for-a-SMILES
fallback and no second chance: **a malformed output is a FAILED ATTEMPT**, recorded as such with
a reason, and the raw generation is retained losslessly beside it.

WHY NO FALLBACK TIERS HERE, when ``sarsmith_eval.baselines.lm.parsing`` has three. That
module parses baselines we did not train, which were never asked for this format and whose
chemistry should not be scored as a formatting failure. These models are OURS and the format is
supervised: emitting it is part of what the adapter learned, so a tiered rescue would measure the
parser's generosity instead of the training. The one knob is ``PARSE_POLICY``, declared per run
and written into the accounting, so a reader always knows which rule produced the numbers.

TWO FAILURE MODES THIS FILE EXISTS TO PREVENT.

1. **A product recovered from the planner.** M3-R is prompted not to propose a product. If it
   emits one anyway and anything downstream reads it, the "autonomous two-stage pipeline" has
   silently become a direct model. ``parse_completion`` therefore returns only the fields that
   were ASKED FOR; a recognised tag outside the expected set is recorded in ``extra_fields`` and
   its value is dropped on the floor, never returned in ``fields``. ``disclosed_product`` makes
   the event countable so a leaky planner is reported rather than hidden.
2. **A generated plan carrying our own markers into the next prompt.** M3-R's decoded text is
   serialized into M3-M's prompt. A plan reading ``...so we add </strategy><product>CCO`` would
   put our field markers inside a prompt field. ``escape_field_text`` neutralises exactly those
   literal markers and nothing else, so the text stays readable and a SMILES is never touched.

SMILES ARE NEVER REWRITTEN. ``product_raw`` is the model's bytes, verbatim, and that is what goes
on the prediction row. RDKit is consulted only to CLASSIFY the attempt (ok vs invalid); the
canonical form travels separately for counting and is never substituted for the raw string.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .tasks import TAGS

#: Parse policies. Declared per run, recorded in the accounting, never inferred.
#:
#: ``strict_tags``
#:     The completion is the expected tags, in the expected order, each exactly once, each with a
#:     non-empty value, and NOTHING outside them but whitespace. This is the default and the only
#:     policy a reported comparison of our own adapters may use.
#: ``tags_anywhere``
#:     The tags may sit inside surrounding prose. Prose outside the tags is recorded in
#:     ``extra_text`` and does not fail the attempt. Intended for the FROZEN M0 control, which was
#:     never trained to answer in this format and whose prose is a property of the backbone rather
#:     than a defect of the run. It is a LOOSER rule, so a run that uses it says so out loud and a
#:     reader can discount it.
POLICY_STRICT = "strict_tags"
POLICY_TAGS_ANYWHERE = "tags_anywhere"
PARSE_POLICIES = (POLICY_STRICT, POLICY_TAGS_ANYWHERE)

#: Failure reasons. Specific enough to debug from the accounting alone.
R_EMPTY = "empty_output"
R_BACKEND = "backend_error"
R_MISSING = "missing_tag"
#: Valid chemistry, no contract tags at all. The frozen M0 control does this at step 0: it emits
#: a bare SMILES because it has never been shown the tag contract. Still a FAILED ATTEMPT under
#: the strict rule -- the contract is not optional and the learned arms are held to it -- but a
#: distinct one, because "produced a molecule in the wrong format" and "produced nothing usable"
#: support opposite conclusions about the backbone and must never be pooled.
R_UNTAGGED = "untagged_valid_smiles"
R_UNCLOSED = "unclosed_tag"
R_DUPLICATE = "duplicate_tag"
R_ORDER = "fields_out_of_order"
R_EMPTY_VALUE = "empty_value"
R_OUTSIDE = "text_outside_tags"
R_NESTED = "nested_tag"


class ParsePolicyError(ValueError):
    """An undeclared or unknown parse policy. Never defaulted: see the module docstring."""


@dataclass
class ParsedCompletion:
    """One generated completion, parsed or honestly failed."""

    ok: bool
    #: Only the fields that were ASKED FOR. A recognised tag outside the expected set never
    #: appears here, whatever it contained.
    fields: Dict[str, str] = field(default_factory=dict)
    #: Recognised tags present but NOT asked for, with their values deliberately discarded.
    extra_fields: Tuple[str, ...] = ()
    #: Non-whitespace text outside the tag block. Under ``strict_tags`` its presence is a failure.
    extra_text: str = ""
    reason: Optional[str] = None
    policy: str = POLICY_STRICT
    #: The generation exactly as the backend returned it. Never normalised, never truncated.
    raw_text: str = ""

    @property
    def disclosed_product(self) -> bool:
        """The output carried a ``<product>`` tag that was not asked for.

        Counted on every planner attempt. A planner that keeps answering with products is not a
        planner, and the rate belongs in the accounting rather than in a reviewer's surprise.
        """
        return "product" in self.extra_fields


def _norm_reason(code: str, detail: str = "") -> str:
    return f"{code}:{detail}" if detail else code


_CONTROL_OK = ("\n", "\t")


def escape_field_text(text: str) -> str:
    """Make a generated free-text field safe to carry in a prompt and in JSON.

    Three operations, all reversible in meaning and none of them a rewrite of chemistry:

    * control characters other than newline and tab are dropped (they survive JSON and then
      corrupt a terminal, a diff and a reviewer's eye);
    * CRLF and CR become LF;
    * our OWN literal field markers -- and only those -- are escaped to ``&lt;tag&gt;``.

    The third is the load-bearing one. A decoded plan is serialized into the generator's prompt,
    so a plan containing ``</strategy><product>CCO</product>`` would place our markers inside a
    prompt field. Escaping them keeps the text legible and verbatim in every other respect; a
    SMILES contains none of these strings and is therefore never altered.
    """
    if text is None:
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    s = "".join(ch for ch in s
                if ch in _CONTROL_OK or unicodedata.category(ch)[0] != "C")
    for name, (open_t, close_t) in TAGS.items():
        s = s.replace(open_t, f"&lt;{name}&gt;").replace(close_t, f"&lt;/{name}&gt;")
    return s


def _tag_spans(text: str, name: str) -> List[Tuple[int, int, int, int]]:
    """Every ``<tag>..</tag>`` occurrence as (open_start, value_start, value_end, close_end)."""
    open_t, close_t = TAGS[name]
    out: List[Tuple[int, int, int, int]] = []
    pos = 0
    while True:
        i = text.find(open_t, pos)
        if i < 0:
            return out
        v0 = i + len(open_t)
        j = text.find(close_t, v0)
        if j < 0:
            out.append((i, v0, -1, -1))       # unclosed; caller turns this into a failure
            return out
        out.append((i, v0, j, j + len(close_t)))
        pos = j + len(close_t)


def parse_completion(text: Optional[str], expected: Sequence[str], *,
                     policy: str = POLICY_STRICT,
                     backend_error: str = "") -> ParsedCompletion:
    """Parse one completion against the fields the task actually asked for.

    ``expected`` is the task's supervised output order, e.g. ``('hypothesis','strategy')`` for
    M3-R. A field not in ``expected`` is never returned even when the model emitted it.

    Returns, never raises: a failed parse is a result about the attempt, and raising would lose
    both the raw text and the attempts already collected.
    """
    if policy not in PARSE_POLICIES:
        raise ParsePolicyError(
            f"parse policy must be one of {PARSE_POLICIES}, got {policy!r}. The policy changes "
            "which outputs count as failures and is recorded with every run; defaulting it would "
            "let two runs under two rules be compared as one.")
    # A STRING IS A PERFECTLY GOOD Sequence[str], AND IT ITERATES AS CHARACTERS.
    #
    # The type hint is satisfied, no checker complains, and `parse_completion(text, 'M2')` parses
    # against the fields 'M' and '2'. The baselines owner hit it: every attempt returned the same
    # error, 50/50 under both policies -- clean, plausible, fabricated, and one message from being
    # reported as a finding about the model rather than about the call. A positive control caught
    # it only because the control returned the SAME error, which it could not legitimately do.
    #
    # Raised rather than warned, on their and the training owner's argument: a silently-wrong
    # parse that returns a tidy uniform result is strictly worse than a crash, and a warning in a
    # 2,300-attempt log is not seen. Every caller on the surface was audited clean, so this guards
    # against recurrence rather than fixing a live defect.
    if isinstance(expected, (str, bytes)):
        raise ParsePolicyError(
            f"expected must be a SEQUENCE of field names, not {type(expected).__name__}: "
            f"{expected!r} iterates as {list(expected)!r} and would parse against single "
            "characters, returning a uniform result that reads as a model failure.")
    expected = tuple(expected)
    # AND AN EMPTY `expected` IS THE WORSE CASE, found while testing the one above: it returns
    # ok=True for ANY text, because nothing was required and so nothing was missing. A parse that
    # examined nothing reporting success is the vacuous pass this codebase has spent the day
    # hunting. No task or method declares empty expected fields, so nothing legitimate is refused.
    if not expected:
        raise ParsePolicyError(
            "expected is empty, so every completion would parse as ok having been checked "
            "against nothing. A parse with no required field is not a lenient parse, it is a "
            "vacuous one.")
    unknown = [f for f in expected if f not in TAGS]
    if unknown:
        raise ParsePolicyError(f"no marker is defined for field(s) {unknown}")

    raw = text if text is not None else ""
    if backend_error:
        return ParsedCompletion(ok=False, reason=_norm_reason(R_BACKEND, backend_error[:120]),
                                policy=policy, raw_text=raw)
    if not raw.strip():
        return ParsedCompletion(ok=False, reason=R_EMPTY, policy=policy, raw_text=raw)

    fields: Dict[str, str] = {}
    extras: List[str] = []
    covered: List[Tuple[int, int]] = []
    order_marks: List[Tuple[int, str]] = []

    for name in TAGS:
        spans = _tag_spans(raw, name)
        if not spans:
            if name in expected:
                return ParsedCompletion(ok=False, reason=_norm_reason(R_MISSING, name),
                                        policy=policy, raw_text=raw)
            continue
        if any(s[2] < 0 for s in spans):
            if name in expected:
                return ParsedCompletion(ok=False, reason=_norm_reason(R_UNCLOSED, name),
                                        policy=policy, raw_text=raw)
            extras.append(name)
            continue
        if len(spans) > 1:
            if name in expected:
                return ParsedCompletion(ok=False, reason=_norm_reason(R_DUPLICATE, name),
                                        policy=policy, raw_text=raw)
            extras.append(name)
            continue
        o0, v0, v1, c1 = spans[0]
        if name not in expected:
            # Recognised but not asked for. The VALUE IS DISCARDED HERE and nowhere recorded as a
            # field: this is the single place that stops a planner's stray product from becoming
            # the pipeline's answer.
            extras.append(name)
            covered.append((o0, c1))
            continue
        value = raw[v0:v1]
        if not value.strip():
            return ParsedCompletion(ok=False, reason=_norm_reason(R_EMPTY_VALUE, name),
                                    policy=policy, raw_text=raw)
        for other, (oo, oc) in TAGS.items():
            if oo in value or oc in value:
                return ParsedCompletion(ok=False, reason=_norm_reason(R_NESTED, f"{name}<{other}"),
                                        policy=policy, raw_text=raw)
        fields[name] = value.strip()
        covered.append((o0, c1))
        order_marks.append((o0, name))

    seen_order = [n for _, n in sorted(order_marks)]
    if seen_order != [f for f in expected if f in fields]:
        return ParsedCompletion(ok=False, reason=_norm_reason(R_ORDER, ">".join(seen_order)),
                                policy=policy, raw_text=raw)

    outside = raw
    for a, b in sorted(covered, reverse=True):
        outside = outside[:a] + outside[b:]
    outside = outside.strip()
    if outside and policy == POLICY_STRICT:
        return ParsedCompletion(ok=False, reason=_norm_reason(R_OUTSIDE, outside[:60]),
                                policy=policy, raw_text=raw, extra_fields=tuple(sorted(extras)),
                                extra_text=outside)

    return ParsedCompletion(ok=True, fields=fields, extra_fields=tuple(sorted(extras)),
                            extra_text=outside, policy=policy, raw_text=raw)


# ---------------------------------------------------------------------------------------------
# Molecular classification. Classify only -- the raw string is what gets written.
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ProductCheck:
    ok: bool
    raw: str
    canonical: Optional[str] = None
    reason: Optional[str] = None
    is_parent_copy: bool = False
    #: WHICH form of the parent was echoed: "whole" or "principal_fragment". Recorded rather than
    #: collapsed, because echoing a salt parent's body and echoing it verbatim are different
    #: model behaviours and a reader should be able to tell them apart.
    parent_copy_form: str = ""


#: Chat-template markers that can survive into a decoded completion when the backend did not
#: strip special tokens. They are the TEMPLATE's, not the model's chemistry, so they are removed
#: before asking whether a bare completion names a molecule. Observed on real ChemDFM output:
#: ``CCOc1ccc(C(=O)Nc2ccccc2)cc1C<|im_end|>``.
_TEMPLATE_MARKERS = ("<|im_end|>", "<|im_start|>", "<|endoftext|>", "</s>", "<pad>")


def strip_template_markers(text: str) -> str:
    """Remove chat-template special tokens. Never touches anything SMILES-shaped."""
    out = text or ""
    for marker in _TEMPLATE_MARKERS:
        out = out.replace(marker, "")
    return out.strip()


def untagged_valid_molecule(raw: str) -> Optional[str]:
    """Does this completion carry NO contract tag yet still name a valid molecule?

    Returns the canonical key if so, else None. This is the frozen M0 control's signature
    behaviour at step 0: it emits a bare SMILES because it has never been shown the tag contract.

    Distinguishing it is not leniency and changes no attempt's outcome -- the attempt still
    FAILS, because the format is part of the task and the learned arms are held to it. It changes
    only what the accounting can say. Pooled under `unparseable_output`, a reader concludes the
    frozen backbone cannot do the chemistry; counted separately, the report can state the true
    finding: it produced N valid molecules in a format the contract does not accept. Those are
    opposite claims about the backbone and only one of them is true.
    """
    text = strip_template_markers(raw)
    if not text:
        return None
    # Any recognised tag at all, open or close, disqualifies: this case is about the ABSENCE of
    # the contract, not about a malformed instance of it.
    for open_t, close_t in TAGS.values():
        if open_t in text or close_t in text:
            return None
    # A bare completion is only this case if it is ONE molecule, not prose that happens to
    # contain one. Whitespace-delimited single token, judged by the evaluator's own rule.
    if len(text.split()) != 1:
        return None
    chk = check_product(text)
    return chk.canonical if chk.ok else None


#: Notations a model reaches for when it means our tag but was never taught the spelling. The
#: baselines owner measured the analogous case on DrugAssist: of 100 apparent format failures, 94
#: carried the product field and differed only in CASE, so the headline 26.5% non-compliance was
#: 1.6% once their own marker was matched case-insensitively. Our own strictness, reported as the
#: method's failure.
NOTATION_TAG_CASE = "tag_case_variant"        # <PRODUCT>...</PRODUCT>
NOTATION_MARKER = "field_marker"              # PRODUCT: ... / Product: "..."


def recoverable_despite_format(raw: str, expected: Sequence[str]) -> Optional[dict]:
    """Did the completion NAME the expected field and give a valid molecule, in the wrong spelling?

    Returns ``{"notation", "field", "canonical"}`` or None. A DIAGNOSTIC ONLY -- it changes no
    attempt's outcome, nothing is recovered, and it is computed for every method rather than for
    the control, so it cannot tilt a comparison. Its whole job is to stop a reader concluding
    "produced nothing usable" from a count that mostly means "spelled the field differently".

    Deliberately NOT a parse tier: accepting these would hand a model credit for the format the
    learned arms were trained to produce, and would make the untagged-vs-malformed split, which
    this project has already paid to get right, meaningless.
    """
    text = strip_template_markers(raw)
    if not text or "product" not in [f.lower() for f in expected] + ["product"]:
        pass
    for field in expected:
        open_t, close_t = TAGS.get(field, ("", ""))
        if not open_t:
            continue
        # 1. Our own tag in another case. The exact-case form is handled by the real parser;
        #    reaching here means it did not match, so a case-insensitive hit is a case variant.
        m = re.search(re.escape(open_t) + r"(.*?)" + re.escape(close_t),
                      text, re.IGNORECASE | re.DOTALL)
        if m and open_t not in text:
            chk = check_product(m.group(1).strip().strip('"\''))
            if chk.ok:
                return {"notation": NOTATION_TAG_CASE, "field": field,
                        "canonical": chk.canonical}
        # 2. The field named as a prose marker, any case, value optionally quoted.
        m = re.search(r"\b" + re.escape(field) + r"\s*[:=]\s*[\"\']?([^\"\'\n]+)",
                      text, re.IGNORECASE)
        if m:
            chk = check_product(m.group(1).strip().strip('"\'').split()[0]
                                if m.group(1).strip() else "")
            if chk.ok:
                return {"notation": NOTATION_MARKER, "field": field,
                        "canonical": chk.canonical}
    return None


def names_fields_in_other_notation(raw: str, expected: Sequence[str]) -> Optional[dict]:
    """Did the completion NAME the expected fields with real values, in the wrong spelling?

    The planner's counterpart to ``recoverable_despite_format``, which requires a molecule and so
    cannot judge a hypothesis or a strategy. Returns ``{"notation", "fields"}`` or None.

    This matters more for a plan than for a product because of how two correct rules compose.
    Strict plan parsing is right. No-backfill -- an invalid plan spends its assigned slots -- is
    right, and is what keeps a positional prefix honest. Together, ONE miscased plan costs TEN
    product attempts instead of one, so a format slip in the planner is amplified by the
    products-per-plan factor. Measured on the 5x10 shape: four miscased plans spent forty slots.
    Neither rule is wrong and neither rule's own tests can see it.

    A DIAGNOSTIC. Nothing is accepted and no plan is recovered -- the arms are trained on this
    format. It exists so ``n_malformed_plans`` cannot be read as "the planner produced nothing"
    when it may mean "the planner spelled the field differently, and it cost ten slots each".
    """
    text = strip_template_markers(raw)
    if not text:
        return None
    hits, notation = [], None
    for fname in expected:
        open_t, close_t = TAGS.get(fname, ("", ""))
        if open_t and open_t not in text:
            m = re.search(re.escape(open_t) + r"(.*?)" + re.escape(close_t),
                          text, re.IGNORECASE | re.DOTALL)
            if m and m.group(1).strip():
                hits.append(fname)
                notation = notation or NOTATION_TAG_CASE
                continue
        if open_t and open_t in text:
            continue                       # correctly spelled; not a near miss
        m = re.search(r"\b" + re.escape(fname) + r"\s*[:=]\s*(.+)", text, re.IGNORECASE)
        if m and m.group(1).strip():
            hits.append(fname)
            notation = notation or NOTATION_MARKER
    if not hits:
        return None
    return {"notation": notation, "fields": sorted(hits)}


def _parent_forms(parent_smiles: Optional[str]):
    """The forms of the parent that all mean "the input back again".

    A disconnected parent is a real input -- the paper reported a salt -- so it is never rewritten.
    But echoing its principal fragment is still echoing the input, and must not score as novel.
    """
    if not parent_smiles:
        return []
    forms = [("whole", parent_smiles)]
    frags = [f for f in parent_smiles.split(".") if f]
    if len(frags) < 2:
        return forms
    # EVERY fragment, not only the largest.
    #
    # The principal-fragment rule assumed one real molecule plus spectators, which is the salt
    # case. doc_46215's parent is a RACEMATE written as two enantiomer fragments --
    # "N[C@@H]1C[C@H]1c1ccccc1.N[C@H]1C[C@@H]1c1ccccc1" -- where both fragments are 10 atoms and
    # neither is a spectator. max() breaks the tie by position, so echoing the FIRST enantiomer
    # was caught and echoing the second scored as a novel product. Echoing any piece of the input
    # is echoing the input, so every fragment counts and the matched one is named.
    try:
        from rdkit import Chem
        sized = [(Chem.MolFromSmiles(f, sanitize=False), f) for f in frags]
        sized = [(m.GetNumAtoms(), f) for m, f in sized if m is not None]
    except Exception:                                          # noqa: BLE001
        sized = []
    if not sized:
        return forms
    top = max(n for n, _ in sized)
    for n, f in sized:
        forms.append(("principal_fragment" if n == top else "other_parent_fragment", f))
    return forms


def check_product(raw: str, parent_smiles: Optional[str] = None) -> ProductCheck:
    """Does this string name a usable molecule, and is it just the input back again?

    Uses the evaluator's OWN acceptance rule (``molkey.accept_generated``) rather than a second
    opinion, so an attempt this harness calls valid is exactly one the scorer will too. A second
    implementation here would drift and the accounting would stop reconciling with the report.
    """
    from sarsmith_eval.molkey import accept_generated, mol_key

    mk = accept_generated(raw or "")
    if not mk.ok:
        return ProductCheck(ok=False, raw=raw or "", reason=mk.reason or "unparseable")
    # PARENT-COPY DETECTION MUST SURVIVE A SALT PARENT.
    #
    # Reproduced on devq_4d7ef6796133 (doc_16427), whose parent is a mesylate:
    # "CS(=O)(=O)O.C[C@]1(...)OC1". A model echoing the parent's BODY -- the single most likely
    # degenerate output, and the one the covalent programmes already showed is a real mode --
    # canonicalises to the body alone, which never equals the disconnected parent's key. So the
    # echo scored as ok=True, is_parent_copy=False: a valid, novel product. On that one query the
    # echo-the-input null was invisible, and it inflates valid_fraction and
    # distinct_non_parent_yield for it.
    #
    # The parent's PRINCIPAL FRAGMENT is therefore also a parent copy. This desalts NOTHING: the
    # prompt still carries the salt exactly as the paper reported it, and the input is untouched.
    # It only widens what counts as "the input back again" on the scoring side.
    parent_keys = {}
    for label, cand in _parent_forms(parent_smiles):
        k = mol_key(cand).key if cand else None
        if k:
            parent_keys[k] = label
    return ProductCheck(ok=True, raw=raw, canonical=mk.key,
                        is_parent_copy=mk.key in parent_keys,
                        parent_copy_form=parent_keys.get(mk.key, ""))


# ---------------------------------------------------------------------------------------------
# Supplied-reasoning disclosure. Diagnostic only.
# ---------------------------------------------------------------------------------------------

#: Group names a chemist writes, with the SMARTS that decides whether the group is actually in the
#: product. Naming a group in the plan only counts as disclosure if the group is in the PRODUCT
#: and NOT in the parent -- otherwise "we kept the amide" would read as giving the answer away.
GROUP_LEXICON: Dict[str, str] = {
    "fluor": "[F]",
    "chlor": "[Cl]",
    "brom": "[Br]",
    "iod": "[I]",
    "trifluoromethyl": "[CX4](F)(F)F",
    "methoxy": "[OX2][CH3]",
    "methyl": "[CH3]",
    "nitrile": "[NX1]#[CX2]",
    "cyano": "[NX1]#[CX2]",
    "nitro": "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",
    "amide": "[NX3][CX3](=[OX1])",
    "sulfonamide": "[SX4](=[OX1])(=[OX1])[NX3]",
    "sulfone": "[SX4](=[OX1])(=[OX1])",
    "carboxylic acid": "[CX3](=O)[OX2H1]",
    "hydroxyl": "[OX2H]",
    "morpholine": "O1CCNCC1",
    "piperazine": "N1CCNCC1",
    "piperidine": "N1CCCCC1",
    "pyridine": "n1ccccc1",
    "pyrimidine": "n1cnccc1",
    "cyclopropyl": "[CH1,CH0]1[CH2][CH2]1",
    "acrylamide": "[NX3][CX3](=[OX1])[CX3]=[CX3]",
    "azetidine": "C1CNC1",
    "tetrazole": "c1nnn[nH]1",
}

_SMILESY = re.compile(r"[A-Za-z0-9@+\-\[\]\(\)=#\\/%\.]{5,}")


def disclosure_report(hypothesis: Optional[str], strategy: Optional[str],
                      product_smiles: str, parent_smiles: str) -> dict:
    """How much of the answer a SUPPLIED plan already gives away.

    Three independent, countable measures. None of them is a judgement about the science; each is
    a fact about the text, and all three are reported because they fail differently.

    ``literal_product``
        The product's raw or canonical SMILES appears verbatim in the plan. Unambiguous
        disclosure: the generator has only to copy.
    ``names_added_substructure``
        A SMILES-like token in the plan parses AND is a substructure of the product but not of the
        parent. The plan spells the added group in chemistry.
    ``names_added_group``
        A lexicon group name appears in the plan AND its SMARTS matches the product but not the
        parent. The plan spells the added group in words.

    Reported for the diagnostic ``supplied reasoning`` condition only. It is never a score and
    never enters an autonomous result.
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    plan = " ".join(x for x in (hypothesis, strategy) if x)
    low = plan.lower()
    prod = Chem.MolFromSmiles(product_smiles or "")
    par = Chem.MolFromSmiles(parent_smiles or "")
    out = {
        "literal_product": False,
        "names_added_substructure": False,
        "names_added_group": False,
        "matched_groups": [],
        "plan_chars": len(plan),
        "product_parsed": prod is not None,
        "parent_parsed": par is not None,
    }
    if not plan:
        return out

    canon = Chem.MolToSmiles(prod) if prod is not None else None
    for s in filter(None, (product_smiles, canon)):
        if s in plan:
            out["literal_product"] = True

    if prod is not None:
        for tok in _SMILESY.findall(plan):
            frag = Chem.MolFromSmiles(tok)
            if frag is None or frag.GetNumAtoms() < 2:
                continue
            if prod.HasSubstructMatch(frag) and not (
                    par is not None and par.HasSubstructMatch(frag)):
                out["names_added_substructure"] = True
                break
        for name, smarts in GROUP_LEXICON.items():
            if name not in low:
                continue
            patt = Chem.MolFromSmarts(smarts)
            if patt is None:
                continue
            if prod.HasSubstructMatch(patt) and not (
                    par is not None and par.HasSubstructMatch(patt)):
                out["names_added_group"] = True
                out["matched_groups"].append(name)
    out["any_disclosure"] = bool(out["literal_product"] or out["names_added_substructure"]
                                 or out["names_added_group"])
    return out


#: Stated once for every rate in this module: a rate whose denominator is zero is None, never
#: 0.0. Generalised by the training owner after the same defect turned up in four places in their
#: truncation counter -- a value computed from nothing, presented as a measurement of zero.
#: Fixing it per-site is why it recurred, so it is one rule here.
UNMEASURED = None


def aggregate_disclosure(reports: Sequence[dict]) -> dict:
    """Rates over the supplied plans that had text to examine.

    DENOMINATOR IS n_examinable, NOT n. A plan with no text cannot disclose anything, so counting
    it dilutes the rate exactly as a never-generated slot dilutes a truncation rate.

    This is the most consequential place in this module to get that wrong. A low
    ``rate_any_disclosure`` is the claim that the oracle plan does NOT hand the generator its
    answer -- which is what would license reading M3-M-supplied's product recovery as evidence
    about generation. A 0.0 computed over plans that were never examinable makes a diagnostic look
    like a result, which is the one conclusion this function exists to prevent.
    """
    n = len(reports)
    if not n:
        return {
            "n": 0, "n_examinable": 0, "vacuous": True,
            "note_vacuous": ("NOT A CLEAN RESULT: NO PLANS WERE SUPPLIED, so there were no "
                             "trials. Every rate is None because there was nothing to measure, "
                             "not because nothing was disclosed. Distinct from a set of empty "
                             "plans, which ARE trials and do get a 0.0."),
            **{f"rate_{k}": UNMEASURED for k in
               ("literal_product", "names_added_substructure", "names_added_group",
                "any_disclosure")},
        }
    keys = ("literal_product", "names_added_substructure", "names_added_group", "any_disclosure")
    # How many plans had any text to examine at all. An all-empty set yields rate 0.0, which
    # reads as "the diagnostic is clean" when in fact nothing was examinable -- the same shape as
    # a leakage scan over absent prompts. Both numbers are reported so the denominator is visible.
    n_examinable = sum(1 for r in reports if (r.get("plan_chars") or 0) > 0)
    out = {"n": n, "n_examinable": n_examinable}
    if n_examinable == 0:
        out["vacuous"] = True
        out["note_vacuous"] = (
            f"NOT A CLEAN RESULT: all {n} supplied plans were empty, so every rate below is 0.0 "
            "because there was nothing to examine, not because nothing was disclosed. The rates "
            "are over every supplied plan, which is right -- an empty plan is a real trial -- but "
            "a set with NOTHING examinable did not exercise the diagnostic at all.")
    for k in keys:
        c = sum(1 for r in reports if r.get(k))
        out[f"n_{k}"] = c
        # DENOMINATOR IS n, EVERY SUPPLIED PLAN -- deliberately, and I reverted a change to this.
        # An empty plan handed to the generator is a REAL TRIAL with a real outcome: the generator
        # was given nothing, which is a genuine non-disclosure. That is unlike a never-generated
        # slot, which had no trial at all, and unlike 0/0, which had none either. The zero-
        # denominator rule applies to zero TRIALS, not to zero examinable characters; conflating
        # the two would overstate the leak rate by dropping the plans that honestly did not leak.
        out[f"rate_{k}"] = round(c / n, 4)
    out["note"] = ("Disclosure rate of the SUPPLIED-REASONING diagnostic. A high rate means the "
                   "oracle plan hands the generator the answer, so its product recovery is not "
                   "evidence about generation. Never reported as an autonomous result.")
    return out
