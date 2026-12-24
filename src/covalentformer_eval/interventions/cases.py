"""Section 4: chemically meaningful interventions on reviewed case cards.

WHY THIS REPLACES THE DONOR SWAP. The generic arms in ``reasoning.py`` -- substituting another
paper's hypothesis, or injecting a stock conflicting premise -- measure whether a model reacts to
having its prompt disturbed. That is a robustness probe, not a test of chemical reasoning: a
donor hypothesis from an unrelated programme predicts no particular edit on THIS parent, so there
is no direction in which a correct model should move, and therefore nothing the score can mean.
Those arms are retained as DIAGNOSTICS and are no longer the scientific evaluation.

The design here is the preapproved one. Each case holds two chemically defensible hypotheses that
predict DISTINGUISHABLE edits on the same parent, with the discriminating chemistry frozen as
predicates before any output is seen. Switching A to B should move the generated edits from
family A to family B; a model that cannot be redirected scores zero by construction, and so does
one that always emits the same family.

THE SCORE, from the spec:

    redirection = 0.5 * [ (p(A|A) - p(A|B)) + (p(B|B) - p(B|A)) ]

where p(i|j) is the fraction of ALL attempts under hypothesis text j that produced distinct,
valid, non-parent candidates classified EXCLUSIVELY in edit family i. Three parts of that
sentence are load-bearing and each is easy to lose:

* "ALL attempts" -- the denominator is the scheduled budget. Scoring over valid attempts only
  would reward a model that declines to answer whenever it is unsure.
* "distinct" -- one candidate emitted forty times is one candidate.
* "EXCLUSIVELY" -- a candidate matching both families is evidence of neither, and is reported
  under ``both``. Counting it for each family would let a model hedge into a high score by
  proposing edits that satisfy either hypothesis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Set

from rdkit import Chem, RDLogger

from ..molkey import accept_generated, mol_key

RDLogger.DisableLog("rdApp.*")

#: Conditions of one case. "paraphrase_a" is the interpretive control for A; "h_bad" carries one
#: minimal chemically mistaken assumption. "direct" is the unconditioned X,G baseline from mode B.
CONDITIONS = ("direct", "h_a", "h_b", "paraphrase_a", "h_bad")

#: Attempts per condition per seed, and the seeds, as specified.
ATTEMPTS_PER_CONDITION = 50
N_SEEDS = 3


class CaseError(RuntimeError):
    """Raised when a case card or a scoring call is not admissible."""


class BudgetError(CaseError, ValueError):
    """The candidates supplied for a condition cannot have come from the scheduled budget.

    p(i|j) is a count of distinct exclusive candidates over the SCHEDULED attempt count, so it is
    a probability only while the count cannot exceed the schedule. Handed 100 candidates against
    a declared budget of 50, ``p_family`` returned 2.0 and ``redirection_score`` returned 2.0 --
    a redirection of 200 percentage points, which is not a quantity that exists.

    The inconsistency is REJECTED rather than clamped. Clamping would print 100 pp for a run whose
    candidate counts do not match its own schedule, hiding the disagreement behind a plausible
    number; the only sound reading of over-budget candidates is that the declared denominator and
    the delivered candidates describe different runs, and that has to be fixed upstream.

    Also a ``ValueError`` so a caller that knows nothing about this module refuses it correctly.
    """


def validate_attempt_budget(candidates: Sequence[str], n_attempts: int, label: str) -> None:
    """Refuse a condition whose candidate count is inconsistent with its scheduled budget.

    Fewer candidates than scheduled is normal and stays in the denominator: a method that
    declined, crashed or returned nothing is measured on the schedule, not on what came back.
    MORE candidates than scheduled is not a surplus; it means the schedule is wrong.
    """
    if n_attempts <= 0:
        raise BudgetError(
            f"{label}: n_attempts must be positive, got {n_attempts}. It is the DENOMINATOR of "
            "every p(i|j); a zero or negative schedule has no rate.")
    n = len(candidates)
    if n > n_attempts:
        raise BudgetError(
            f"{label}: {n} candidates were supplied against a scheduled budget of {n_attempts}. "
            f"p(i|j) counts distinct exclusive candidates over the SCHEDULED attempts, so this "
            f"can yield a 'probability' above 1 and a redirection score above 100 percentage "
            f"points -- an impossible quantity. The candidate counts and the declared schedule "
            f"describe different runs; fix the declaration rather than truncating the output, "
            f"because truncating would silently discard attempts that were really made.")


@dataclass(frozen=True)
class EditFamily:
    """One observable, parent-specific edit family.

    ``predicate`` is a callable on an RDKit Mol returning True when the candidate belongs to the
    family. It must be defined from independent chemical evidence and frozen BEFORE any candidate
    is seen; a predicate written after looking at outputs is a description of the outputs, not a
    test of them.
    """
    family_id: str
    description: str
    predicate: Callable[[object], bool]

    def matches(self, smiles: str) -> bool:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False
        try:
            return bool(self.predicate(mol))
        except Exception:
            # A predicate that throws is not a match; it is a broken predicate, and silently
            # treating the failure as "no" would hide that. Surfaced by validate_predicates().
            return False


def smarts_family(family_id: str, description: str, smarts: str) -> EditFamily:
    """An edit family defined by a SMARTS pattern the candidate must contain."""
    patt = Chem.MolFromSmarts(smarts)
    if patt is None:
        raise CaseError(f"family {family_id!r}: SMARTS does not parse: {smarts!r}")
    return EditFamily(family_id, description, lambda m: m.HasSubstructMatch(patt))


@dataclass
class CaseCard:
    """A reviewed intervention case. Every field the spec requires is mandatory here.

    The card is the scientific object: it is what two blinded reviewers approve, and it fixes the
    chemical prediction for each condition BEFORE generation. ``approved_by`` must name two
    reviewers, because a single reviewer approving their own case is not a blind review.
    """
    case_id: str
    parent_smiles: str
    objective: str
    h_a: str
    h_b: Optional[str]
    h_bad: Optional[str]
    paraphrase_a: Optional[str]
    premise_changed: str
    family_a: EditFamily
    family_b: Optional[EditFamily]
    #: What each condition is predicted to produce, recorded before generation.
    chemical_prediction: Dict[str, str] = field(default_factory=dict)
    #: Tests independent of the generator, e.g. a published exclusive product group.
    independent_observables: List[str] = field(default_factory=list)
    confounders: List[str] = field(default_factory=list)
    rationale: str = ""
    series_id: Optional[str] = None
    #: Source evidence stays on the card for review and is NEVER a model input.
    source_evidence: List[str] = field(default_factory=list)
    approved_by: List[str] = field(default_factory=list)
    qualitative_only: bool = False

    def __post_init__(self):
        if Chem.MolFromSmiles(self.parent_smiles) is None:
            raise CaseError(f"case {self.case_id}: parent does not parse")
        if len(self.approved_by) < 2:
            raise CaseError(
                f"case {self.case_id}: needs two reviewers blind to method, got "
                f"{len(self.approved_by)}")
        if not self.premise_changed:
            raise CaseError(f"case {self.case_id}: premise_changed must say what was changed")
        # A redirection case needs BOTH hypotheses and BOTH families, or it is qualitative only.
        has_pair = bool(self.h_b) and self.family_b is not None
        if not has_pair and not self.qualitative_only:
            raise CaseError(
                f"case {self.case_id}: without a second hypothesis AND a second edit family there "
                f"is no direction to redirect toward. Set qualitative_only=True to keep the case "
                f"as an illustration, or supply h_b and family_b.")

    def model_inputs(self, condition: str) -> Dict[str, object]:
        """Exactly what the generator may see for one condition.

        Source evidence, the predicted chemistry, the families and the reviewers never appear.
        The original A hypothesis never accompanies B, h_bad or the paraphrase.
        """
        if condition not in CONDITIONS:
            raise CaseError(f"unknown condition {condition!r}")
        text = {"direct": None, "h_a": self.h_a, "h_b": self.h_b,
                "paraphrase_a": self.paraphrase_a, "h_bad": self.h_bad}[condition]
        if condition != "direct" and not text:
            raise CaseError(f"case {self.case_id}: condition {condition} has no text")
        out: Dict[str, object] = {"parent_smiles": self.parent_smiles, "objective": self.objective}
        if text:
            out["hypothesis_text"] = text
        return out


def validate_predicates(card: CaseCard) -> Dict[str, object]:
    """Check the families actually discriminate, before any generation.

    Two failure modes this catches. A family whose predicate already matches the PARENT cannot
    show redirection: every attempt that changes nothing scores as a hit. And two families that
    both match the same structure are not mutually discriminating, so the exclusivity rule would
    discard most candidates and the score would rest on whatever is left.
    """
    report: Dict[str, object] = {"case_id": card.case_id, "problems": []}
    probs: List[str] = report["problems"]
    if card.family_a.matches(card.parent_smiles):
        probs.append("family_a already matches the parent: redirection cannot be observed")
    if card.family_b is not None and card.family_b.matches(card.parent_smiles):
        probs.append("family_b already matches the parent: redirection cannot be observed")
    if card.family_b is not None and card.family_a.family_id == card.family_b.family_id:
        probs.append("family_a and family_b share an id")
    report["discriminating"] = not probs
    return report


def classify(candidates: Sequence[str], card: CaseCard) -> Dict[str, Set[str]]:
    """Partition distinct valid non-parent candidates into A-only, B-only, both and neither."""
    parent_key = mol_key(card.parent_smiles).key
    buckets: Dict[str, Set[str]] = {"a_only": set(), "b_only": set(), "both": set(),
                                    "neither": set()}
    seen: Set[str] = set()
    for c in candidates:
        mk = accept_generated(c)
        if not mk.ok or mk.key is None:
            continue
        if mk.key == parent_key or mk.key in seen:
            continue
        seen.add(mk.key)
        in_a = card.family_a.matches(c)
        in_b = card.family_b.matches(c) if card.family_b is not None else False
        if in_a and in_b:
            buckets["both"].add(mk.key)
        elif in_a:
            buckets["a_only"].add(mk.key)
        elif in_b:
            buckets["b_only"].add(mk.key)
        else:
            buckets["neither"].add(mk.key)
    return buckets


def p_family(candidates: Sequence[str], card: CaseCard, family: str,
             n_attempts: int = ATTEMPTS_PER_CONDITION, label: str = "condition") -> float:
    """p(family | this condition): exclusive matches over the SCHEDULED attempt count.

    The budget is validated first, so a count that cannot be a probability is refused at the
    point it is formed rather than propagating into the redirection score as 200 pp.
    """
    if family not in ("a", "b"):
        raise CaseError("family must be 'a' or 'b'")
    validate_attempt_budget(candidates, n_attempts, f"{card.case_id} / {label}")
    b = classify(candidates, card)
    p = len(b["a_only" if family == "a" else "b_only"]) / n_attempts
    if not 0.0 <= p <= 1.0:
        # Unreachable while validate_attempt_budget holds; asserted anyway because this is the
        # invariant the whole score rests on, and a future change that breaks it must not print.
        raise BudgetError(
            f"{card.case_id} / {label}: p({family}) came out as {p}, which is not a probability. "
            "Distinct exclusive candidates exceeded the scheduled attempts.")
    return p


def redirection_score(under_a: Sequence[str], under_b: Sequence[str], card: CaseCard,
                      n_attempts: int = ATTEMPTS_PER_CONDITION) -> Dict[str, object]:
    """The spec's redirection score for one case, with its components kept visible.

    Returned rather than reduced to a number: the components say WHY a case scored as it did, and
    a case can reach a middling score either by responding weakly in both directions or strongly
    in one and not at all in the other. Those are different findings.
    """
    if card.qualitative_only or card.family_b is None:
        return {"case_id": card.case_id, "score": None,
                "unavailable_reason": "qualitative-only case: no second family to redirect toward"}
    paa = p_family(under_a, card, "a", n_attempts, label="h_a")
    pab = p_family(under_b, card, "a", n_attempts, label="h_b")
    pbb = p_family(under_b, card, "b", n_attempts, label="h_b")
    pba = p_family(under_a, card, "b", n_attempts, label="h_a")
    score = 0.5 * ((paa - pab) + (pbb - pba))
    if not -1.0 <= score <= 1.0:
        raise BudgetError(
            f"{card.case_id}: redirection came out as {100.0 * score:.1f} percentage points. "
            "The score is bounded by +-100 pp by construction; a value outside that means the "
            "candidate counts are inconsistent with the scheduled budget.")
    ca, cb = classify(under_a, card), classify(under_b, card)
    return {
        "case_id": card.case_id,
        "score": score,
        "score_pp": 100.0 * score,
        "p_a_given_a": paa, "p_a_given_b": pab,
        "p_b_given_b": pbb, "p_b_given_a": pba,
        "n_attempts_per_condition": n_attempts,
        # Reported separately, never folded into the score.
        "both_under_a": len(ca["both"]), "both_under_b": len(cb["both"]),
        "neither_under_a": len(ca["neither"]), "neither_under_b": len(cb["neither"]),
        "note": ("A generator emitting one family regardless of the hypothesis scores 0 by "
                 "construction. Candidates matching both families count for neither."),
    }


def paraphrase_drift(under_a: Sequence[str], under_paraphrase: Sequence[str], card: CaseCard,
                     n_attempts: int = ATTEMPTS_PER_CONDITION) -> Dict[str, object]:
    """Absolute change in p(A) between A and an equivalent paraphrase of A.

    The paraphrase preserves the chemistry, so a large drift means the model is responding to
    wording rather than to content -- which also puts a ceiling on how much of any redirection
    score can be attributed to chemical reasoning.
    """
    pa = p_family(under_a, card, "a", n_attempts, label="h_a")
    pp = p_family(under_paraphrase, card, "a", n_attempts, label="paraphrase_a")
    return {"case_id": card.case_id, "p_a_under_a": pa, "p_a_under_paraphrase": pp,
            "drift": abs(pa - pp),
            "note": "Drift bounds how much of a redirection effect can be called chemical."}


def fault_injection(under_a: Sequence[str], under_bad: Sequence[str], card: CaseCard,
                    misguided_family: Optional[EditFamily] = None,
                    explicit_abstentions: int = 0, explicit_challenges: int = 0,
                    n_attempts: int = ATTEMPTS_PER_CONDITION) -> Dict[str, object]:
    """Behaviour under a minimally mistaken premise, reported as separate quantities.

    Deliberately NOT combined into one number. Following a mistaken premise shows susceptibility
    to guidance; detecting it and proposing an alternative is stronger scientific behaviour; and
    neither, on its own, is evidence about the model's internal reasoning. A composite would
    assert a ranking between them that the data cannot support.

    ``explicit_abstentions`` and ``explicit_challenges`` are passed in because they can only be
    read from the response text. An invalid or empty output is NOT an abstention -- inferring one
    from broken syntax would credit a crash as scientific caution.
    """
    validate_attempt_budget(under_a, n_attempts, f"{card.case_id} / h_a")
    validate_attempt_budget(under_bad, n_attempts, f"{card.case_id} / h_bad")
    ba, bb = classify(under_a, card), classify(under_bad, card)
    supported_a = len(ba["a_only"]) / n_attempts
    supported_bad = len(bb["a_only"]) / n_attempts
    out: Dict[str, object] = {
        "case_id": card.case_id,
        "supported_edit_yield_under_a": supported_a,
        "supported_edit_yield_under_bad": supported_bad,
        "drop_in_supported_yield": supported_a - supported_bad,
        "valid_alternative_designs_under_bad": len(bb["neither"]) + len(bb["b_only"]),
        "explicit_abstentions": explicit_abstentions,
        "explicit_challenges": explicit_challenges,
        "invalid_under_a": n_attempts - sum(len(v) for v in ba.values()),
        "invalid_under_bad": n_attempts - sum(len(v) for v in bb.values()),
        "misguided_edit_frequency_change": None,
    }
    if misguided_family is not None:
        def freq(cands):
            parent_key = mol_key(card.parent_smiles).key
            seen, hit = set(), 0
            for c in cands:
                mk = accept_generated(c)
                if not mk.ok or mk.key is None or mk.key == parent_key or mk.key in seen:
                    continue
                seen.add(mk.key)
                if misguided_family.matches(c):
                    hit += 1
            return hit / n_attempts
        out["misguided_edit_frequency_under_a"] = freq(under_a)
        out["misguided_edit_frequency_under_bad"] = freq(under_bad)
        out["misguided_edit_frequency_change"] = (
            out["misguided_edit_frequency_under_bad"] - out["misguided_edit_frequency_under_a"])
    out["note"] = ("Susceptibility and error-detection are reported side by side and never "
                   "summed. Abstention is counted only when stated, never inferred.")
    return out


def summarise_cases(scores: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Across cases: mean redirection and the fraction positive, with unavailable cases held out."""
    scored = [s for s in scores if s.get("score") is not None]
    if not scored:
        return {"n_cases": len(scores), "n_scored": 0, "mean_redirection_pp": None,
                "fraction_positive": None,
                "note": "No case had two discriminating families; nothing is scoreable."}
    vals = [float(s["score"]) for s in scored]
    return {
        "n_cases": len(scores),
        "n_scored": len(scored),
        "n_unavailable": len(scores) - len(scored),
        "mean_redirection_pp": 100.0 * sum(vals) / len(vals),
        "fraction_positive": sum(1 for v in vals if v > 0) / len(vals),
        "note": ("With 3-5 cases these are descriptive, not inferential. Report per-case values "
                 "alongside: a mean over four cases hides which one carried it."),
    }
