"""Section 5: historical covalent programmes and the ZAP70 Mol1 evaluation.

This section asks whether the model can re-derive a real medicinal-chemistry programme's next
compound from the state of knowledge BEFORE that compound existed. It is the most seductive
evaluation in the suite and the easiest to fake, so the guards matter more than the metric.

Three failure modes have already been observed on this corpus and are blocked here:

``echo``
    The model proposes the input molecule back. On the covalent programmes this was the single
    most common output, and it scored well on similarity while being worth nothing. A proposal
    identical to the parent is recorded as an echo and excluded from the hit count.
``hindsight``
    Scoring a programme step against compounds published LATER than that step. ``as_of`` dates
    are mandatory on every programme step, and a reference dated after the step is refused.
``retrospective target choice``
    Picking the anchor residue or target after seeing what the model produced. Programme cards
    are frozen configuration, loaded from disk, never derived from predictions.

The ZAP70 Mol1 case carries one extra constraint from the project's own history: an earlier
headline number (0.469 MAE) came from pair leakage and is NOT reproducible; the honest rebuild is
0.723. This module therefore refuses to score a Mol1 evaluation whose split has not been declared
leakage-checked.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, asdict
from datetime import date
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..molkey import mol_key

#: The canonical ZAP70 anchor. Anything labelled Cys560 predates the May-2026 correction.
ZAP70_ANCHOR_RESIDUE = "CYS346"
ZAP70_TARGET_CHEMBL = "CHEMBL2803"

#: The leakage-free ZAP70 baseline. Quoted so a regression is visible, never as a target to beat.
ZAP70_HONEST_BASELINE_MAE = 0.723
ZAP70_RETRACTED_MAE = 0.469


class ProgrammeError(ValueError):
    """Raised when an evaluation would be scientifically invalid rather than merely empty."""


# ---------------------------------------------------------------------------------------------
# chronological eligibility is NOT experimental success
# ---------------------------------------------------------------------------------------------
#: The four SAR-recovery categories, each reported independently.
#:
#: The previous version had two arms, "retrospective" and "prospective", and the report rendered
#: the prospective arm under the heading ``improved``. That conflated two different claims:
#:
#:   * WHEN a compound was published -- a date comparison, always decidable; and
#:   * WHETHER it was experimentally better -- a measurement comparison, often not decidable.
#:
#: A compound published later is not thereby better. Medicinal-chemistry programmes publish the
#: compounds that failed as readily as the ones that worked, and this corpus's own record shows
#: it: of the mock-free, real covalent programmes, recovering a later compound said nothing about
#: whether the programme considered it an advance. Scoring "published afterwards" and calling the
#: column "improved" credited a model for anticipating a failure.
#:
#: So: ``known`` and ``future`` are chronology. ``improved`` and ``unsuccessful`` are experiment,
#: and each requires COMPARABLE evidence (same endpoint, same assay context, both values present)
#: judged against a criterion fixed BEFORE scoring. Where the evidence does not settle it the
#: outcome is ``unknown`` and stays unknown -- never defaulted into either arm.
#: THE TWO PROTOCOLS. They answer different questions and share no category.
#:
#: ``chronological_replay``
#:     Stand at a dated cutoff and ask what the programme went on to discover. Chronology is the
#:     experiment: ``known`` (already public at the cutoff) and ``future`` (published after it) are
#:     the whole point, and every step needs an ``as_of``.
#:
#: ``retrospective_analogue_recovery``
#:     Given the programme's own context compounds, ask which of its measured analogues the model
#:     re-derives. Chronology plays NO part. There is no cutoff, no before and no after, and the
#:     protocol is used precisely where publication dates are unavailable or meaningless -- the
#:     FGFR4 series being the case in hand.
#:
#: The two are never mixed and the retrospective protocol NEVER falls back to the chronological
#: one. A step with no ``as_of`` under chronological replay is refused, not quietly reclassified:
#: inventing an order (by file position, by list index, by ChEMBL id, by anything) and then
#: scoring "what came next" against it would fabricate the experiment outright. If the dates are
#: not there, the chronological question cannot be asked and the retrospective one must be
#: declared explicitly.
PROTOCOL_CHRONOLOGICAL = "chronological_replay"
PROTOCOL_RETROSPECTIVE = "retrospective_analogue_recovery"
PROTOCOLS = (PROTOCOL_CHRONOLOGICAL, PROTOCOL_RETROSPECTIVE)

RECOVERY_KNOWN = "known"
RECOVERY_FUTURE = "future"
RECOVERY_IMPROVED = "improved"
RECOVERY_UNSUCCESSFUL = "unsuccessful"
RECOVERY_UNKNOWN = "unknown"

#: Reported independently, in this order. improved/unsuccessful/unknown PARTITION future; known is
#: disjoint from all three. Nothing here is the sum or the complement of anything else.
RECOVERY_CATEGORIES = (RECOVERY_KNOWN, RECOVERY_FUTURE, RECOVERY_IMPROVED,
                       RECOVERY_UNSUCCESSFUL, RECOVERY_UNKNOWN)

#: Which categories each protocol reports. The retrospective protocol reports NO chronological
#: category -- not zero, absent. A retrospective row printing ``n_future = 0`` would assert that
#: nothing was published after a cutoff that the run never had.
CHRONOLOGICAL_CATEGORIES = (RECOVERY_KNOWN, RECOVERY_FUTURE)
EXPERIMENTAL_CATEGORIES = (RECOVERY_IMPROVED, RECOVERY_UNSUCCESSFUL, RECOVERY_UNKNOWN)
PROTOCOL_CATEGORIES = {
    PROTOCOL_CHRONOLOGICAL: RECOVERY_CATEGORIES,
    PROTOCOL_RETROSPECTIVE: EXPERIMENTAL_CATEGORIES,
}

#: A reference may not carry its own verdict. These were accepted before and are now refused:
#: ``successful: false`` and ``improvement: 0.8`` are conclusions, and a card that states the
#: conclusion makes the criterion decorative -- the number is then whatever the card's author
#: believed, with no endpoint, no assay and no threshold to check it against.
ASSERTED_OUTCOME_FIELDS = ("improvement", "successful", "improved", "is_improvement")

LOWER_IS_BETTER = "lower_is_better"
HIGHER_IS_BETTER = "higher_is_better"
IMPROVEMENT_DIRECTIONS = (LOWER_IS_BETTER, HIGHER_IS_BETTER)


@dataclass(frozen=True)
class ImprovementCriterion:
    """What counts as an experimental improvement, fixed BEFORE any candidate is scored.

    ``prespecified_on`` is mandatory and is the whole point: a threshold chosen after seeing which
    recovered compounds happened to be better is a description of the result, not a test of it.
    The date is recorded in the report so a reader can check it against the run.

    ``require_same_assay`` defaults to True. Two IC50s from different assays are not a fold
    change: inter-laboratory variability on this corpus runs around 0.28 log units, which is the
    same size as most of the improvements a programme reports. Comparing across assays would
    manufacture both improvements and failures out of assay noise.
    """
    endpoint: str
    direction: str = LOWER_IS_BETTER
    min_fold_change: float = 1.0
    require_same_assay: bool = True
    require_same_units: bool = True
    prespecified_on: Optional[str] = None

    def __post_init__(self):
        if not self.endpoint:
            raise ProgrammeError("an improvement criterion must name the endpoint it judges")
        if self.direction not in IMPROVEMENT_DIRECTIONS:
            raise ProgrammeError(
                f"direction must be one of {IMPROVEMENT_DIRECTIONS}, got {self.direction!r}")
        if self.min_fold_change < 1.0:
            raise ProgrammeError(
                f"min_fold_change must be >= 1.0 (a fold change of {self.min_fold_change} would "
                "call a worse compound improved)")
        if not self.prespecified_on:
            raise ProgrammeError(
                "an improvement criterion must record prespecified_on: a threshold set after "
                "seeing which recovered compounds were better is not a criterion.")

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


def improvement_fold(reference: Dict[str, object], baseline: Optional[Dict[str, object]],
                     criterion: Optional[ImprovementCriterion]) -> Optional[float]:
    """The fold change the evidence GUARANTEES, or None when it is not comparable.

    None rather than 0.0 or 1.0: "we cannot compare these" and "it did not improve" are different
    findings, and a magnitude reported for an incomparable pair would be a fabricated number.

    For point measurements this is the ordinary ratio. For a CENSORED readout it is the least
    favourable corner of the two intervals -- what the bound establishes, not the nominal ratio of
    the two printed numbers. A "<10 against 100" pair guarantees at least 10x; reporting it as
    exactly 10x would present a bound as a measurement.
    """
    cat, _reason = classify_outcome(reference, baseline, criterion)
    if cat == RECOVERY_UNKNOWN:
        return None
    assert criterion is not None and baseline is not None     # implied by cat != unknown
    ref_m = reference.get("measurement")
    if not isinstance(ref_m, dict):
        return None
    ref_lo, ref_hi, _ = measurement_interval(ref_m)
    base_lo, base_hi, _ = measurement_interval(baseline)
    if ref_lo is None or base_lo is None:
        return None
    _cat, fold = _bound_outcome(ref_lo, ref_hi, base_lo, base_hi, criterion)
    if fold is None or not math.isfinite(fold):
        return None
    return fold


#: Censoring relations a measurement may carry. ``=`` (or an absent relation) is a point value;
#: the others are BOUNDS and are preserved all the way into the outcome classification.
#:
#: WHY THIS EXISTS. The previous version read ``measurement["value"]`` and ignored
#: ``measurement["relation"]`` entirely, so a successor reported as ">10 nM" against a 100 nM
#: baseline was scored as a clean 10x improvement. It is not: ">10" says the true IC50 lies
#: somewhere above 10 nM, which includes 10 uM. The bound does not establish the improvement, and
#: a bound that does not establish it is not weak evidence of it -- it is no evidence either way.
#: Censored assay readouts are the norm at the potent and the inactive end of every programme, so
#: this was not a corner case.
RELATION_POINT = ("=", "==", None, "")
RELATION_LOWER_BOUNDED = (">", ">=")     # true value is at or above `value`
RELATION_UPPER_BOUNDED = ("<", "<=")     # true value is at or below `value`
KNOWN_RELATIONS = frozenset({"=", "==", ">", ">=", "<", "<="})


def measurement_interval(m: Dict[str, object]) -> Tuple[Optional[float], Optional[float], str]:
    """(low, high, reason) -- the closed interval the true value is known to lie in.

    ``high`` is ``math.inf`` for a lower-bounded (``>``) readout and ``low`` is 0.0 for an
    upper-bounded (``<``) one. A reason is returned, and the interval is (None, None), when the
    readout cannot be turned into an interval at all:

      * a NON-FINITE value (NaN, Infinity, -Infinity). NaN is not a measurement and infinity is
        not a concentration; both arrive from failed parses and unit conversions, and both used to
        survive into the fold change. ``100/NaN >= 2`` is False and ``100/inf >= 2`` is False, so
        each quietly became an ``unsuccessful`` -- a definite experimental verdict manufactured
        out of a broken number.
      * a non-positive value, which has no fold change.
      * an unrecognised relation, e.g. ``~`` or ``>>``. Refused rather than guessed: treating
        ``>>`` as ``>`` or as ``=`` are different scientific claims and the manifest has to say
        which.
    """
    rel = m.get("relation")
    rel = rel if rel is None else str(rel).strip()
    if rel not in RELATION_POINT and rel not in KNOWN_RELATIONS:
        return None, None, f"unrecognised censoring relation {rel!r}"
    try:
        v = float(m["value"])                                  # type: ignore[index]
    except (KeyError, TypeError, ValueError):
        return None, None, "a measurement value is not numeric"
    if math.isnan(v) or math.isinf(v):
        return None, None, (f"the measurement value is non-finite ({m.get('value')!r}); NaN and "
                            "infinity are not measurements and cannot bound one")
    if v <= 0:
        return None, None, "a non-positive value has no fold change"
    if rel in RELATION_LOWER_BOUNDED:
        return v, math.inf, ""
    if rel in RELATION_UPPER_BOUNDED:
        return 0.0, v, ""
    return v, v, ""


def _bound_outcome(ref_lo: float, ref_hi: float, base_lo: float, base_hi: float,
                   criterion: "ImprovementCriterion") -> Tuple[str, Optional[float]]:
    """(category, guaranteed fold) from the two intervals alone.

    The question a censored readout forces is not "what is the fold change" but "what does the
    bound ESTABLISH". With the successor's true value in [ref_lo, ref_hi] and the baseline's in
    [base_lo, base_hi], and ``T`` the prespecified minimum fold change:

      * ``improved``     iff the criterion holds for EVERY value in both intervals, i.e. at the
                         least favourable corner;
      * ``unsuccessful`` iff it fails at every value, i.e. at the MOST favourable corner;
      * ``unknown``      otherwise -- the interval straddles the threshold, so the evidence is
                         consistent with both and settles neither.

    The fold returned for an ``improved`` verdict is the GUARANTEED one (the least favourable
    corner), never the nominal ratio of the two reported numbers: a "<10 nM against 100 nM" pair
    establishes "at least 10x" and reporting it as exactly 10x would overstate a bound as a
    measurement.
    """
    t = criterion.min_fold_change
    if criterion.direction == LOWER_IS_BETTER:
        # fold = base / ref ; worst case = base_lo / ref_hi, best case = base_hi / ref_lo
        worst = (base_lo / ref_hi) if math.isfinite(ref_hi) else 0.0
        best = math.inf if (ref_lo == 0 or math.isinf(base_hi)) else (base_hi / ref_lo)
    else:
        # fold = ref / base ; worst case = ref_lo / base_hi, best case = ref_hi / base_lo
        worst = (ref_lo / base_hi) if math.isfinite(base_hi) else 0.0
        best = math.inf if (base_lo == 0 or math.isinf(ref_hi)) else (ref_hi / base_lo)
    if worst >= t:
        return RECOVERY_IMPROVED, worst
    if best < t:
        return RECOVERY_UNSUCCESSFUL, best
    return RECOVERY_UNKNOWN, None


def _censoring_note(m: Dict[str, object]) -> str:
    rel = m.get("relation")
    rel = "" if rel is None else str(rel).strip()
    return f"{rel}{m.get('value')}" if rel and rel not in ("=", "==") else f"{m.get('value')}"


def _measurement(obj: Optional[Dict[str, object]], what: str) -> Optional[Dict[str, object]]:
    if obj is None:
        return None
    if not isinstance(obj, dict):
        raise ProgrammeError(f"{what}: a measurement must be an object, got {type(obj).__name__}")
    return obj


def classify_outcome(reference: Dict[str, object],
                     baseline: Optional[Dict[str, object]],
                     criterion: Optional[ImprovementCriterion]) -> Tuple[str, str]:
    """(category, reason) for ONE future reference: improved, unsuccessful or unknown.

    Every path that cannot establish comparability returns ``unknown`` with the reason, and the
    reason travels into the report. An unknown is a real measurement outcome -- "the literature
    does not say" -- and is never redistributed into improved or unsuccessful to make the
    categories add up to something tidier.
    """
    if criterion is None:
        return RECOVERY_UNKNOWN, "no prespecified improvement criterion was declared"
    ref_m = _measurement(reference.get("measurement"), "reference")
    base_m = _measurement(baseline, "baseline")
    if ref_m is None:
        return RECOVERY_UNKNOWN, "the successor carries no measurement"
    if base_m is None:
        return RECOVERY_UNKNOWN, "the step declares no baseline measurement to compare against"
    for side, m in (("successor", ref_m), ("baseline", base_m)):
        if m.get("value") is None:
            return RECOVERY_UNKNOWN, f"the {side} measurement has no value"
        if str(m.get("endpoint") or "") != criterion.endpoint:
            return RECOVERY_UNKNOWN, (
                f"the {side} endpoint {m.get('endpoint')!r} is not the criterion endpoint "
                f"{criterion.endpoint!r}; the two are not comparable")
    if criterion.require_same_units and (ref_m.get("units") != base_m.get("units")):
        return RECOVERY_UNKNOWN, (
            f"units differ ({base_m.get('units')!r} vs {ref_m.get('units')!r}); "
            "a fold change across units is not a measurement")
    if criterion.require_same_assay:
        a, b = ref_m.get("assay_id"), base_m.get("assay_id")
        if a is None or b is None:
            return RECOVERY_UNKNOWN, "assay context is not recorded on both sides"
        if a != b:
            return RECOVERY_UNKNOWN, (
                f"assay context differs ({b!r} vs {a!r}); a cross-assay ratio is not a "
                "comparable experimental improvement")
    ref_lo, ref_hi, why = measurement_interval(ref_m)
    if ref_lo is None:
        return RECOVERY_UNKNOWN, f"successor: {why}"
    base_lo, base_hi, why = measurement_interval(base_m)
    if base_lo is None:
        return RECOVERY_UNKNOWN, f"baseline: {why}"
    assert ref_hi is not None and base_hi is not None   # paired with the None checks above
    cat, fold = _bound_outcome(ref_lo, ref_hi, base_lo, base_hi, criterion)
    shown = f"{_censoring_note(ref_m)} vs {_censoring_note(base_m)}"
    censored = any(str(m.get("relation") or "=").strip() not in ("=", "==")
                   for m in (ref_m, base_m))
    where = (f"on {criterion.endpoint} in assay {ref_m.get('assay_id')!r} ({shown})")
    if cat is RECOVERY_IMPROVED or cat == RECOVERY_IMPROVED:
        qual = "at least " if censored else ""
        return RECOVERY_IMPROVED, (
            f"{qual}{fold:.3g}x {where} "
            f"(criterion: >={criterion.min_fold_change}x, {criterion.direction})")
    if cat == RECOVERY_UNSUCCESSFUL:
        qual = "at most " if censored else ""
        return RECOVERY_UNSUCCESSFUL, (
            f"{qual}{fold:.3g}x {where} does not reach the prespecified "
            f"{criterion.min_fold_change}x")
    return RECOVERY_UNKNOWN, (
        f"the censored readout {shown} {where.split(' (')[0]} straddles the prespecified "
        f"{criterion.min_fold_change}x threshold: the bound is consistent with an improvement and "
        f"with a failure, so it establishes neither")


@dataclass(frozen=True)
class ProgrammeStep:
    """One decision point in a historical programme.

    ``as_of`` is the date the programme stood at this step. Everything the model may be shown and
    everything it may be scored against must predate or equal it.
    """
    step_id: str
    programme: str
    parent_smiles: str
    #: The cutoff, under chronological replay. None under the retrospective protocol, where no
    #: cutoff exists; it is never defaulted, inferred or synthesised.
    as_of: Optional[date] = None
    protocol: str = PROTOCOL_CHRONOLOGICAL
    target_chembl: Optional[str] = None
    anchor_residue: Optional[str] = None
    #: published successors, each with its own publication date
    references: List[Dict[str, object]] = field(default_factory=list)
    #: The parent's OWN measured value at this step, the only thing a successor can be an
    #: improvement over. Without it no fold change is comparable and every future outcome is
    #: unknown -- which is the correct report, not a reason to compare against something else.
    baseline_measurement: Optional[Dict[str, object]] = None
    #: The frozen improvement criterion. None means improvement was never prespecified here.
    improvement_criterion: Optional[ImprovementCriterion] = None
    #: CANONICAL keys of every molecule marked ``support`` ANYWHERE in this task (all steps of
    #: the programme card), populated by ``build_steps``. Exclusion is per MOLECULE, not per
    #: record: see ``recovery_references``.
    task_support_keys: frozenset = frozenset()

    def __post_init__(self):
        if self.protocol not in PROTOCOLS:
            raise ProgrammeError(
                f"step {self.step_id!r}: protocol must be one of {PROTOCOLS}, got "
                f"{self.protocol!r}")
        if self.protocol == PROTOCOL_CHRONOLOGICAL and self.as_of is None:
            raise ProgrammeError(
                f"step {self.step_id!r}: chronological replay requires an as_of date. Without one "
                f"there is no cutoff, so 'what came next' has no meaning -- and deriving an order "
                f"from list position or identifier would manufacture the chronology the "
                f"experiment is supposed to test. Declare protocol "
                f"'{PROTOCOL_RETROSPECTIVE}' instead if the dates are genuinely unavailable.")

    @property
    def categories(self) -> Tuple[str, ...]:
        """The categories THIS step reports, which depend on its protocol."""
        return PROTOCOL_CATEGORIES[self.protocol]

    def support_references(self) -> List[Dict[str, object]]:
        """Records explicitly MARKED support: compounds served to the model as context.

        A support compound is an input. Scoring recovery against the compounds the model was shown
        measures transcription, and on this corpus echoing the input was the single most common
        output -- the set-level form of exactly that failure.

        This is the per-RECORD view, used for counting what the card declared. What is actually
        held out is the per-MOLECULE set; see ``recovery_references``.
        """
        return [r for r in self.references if r.get("support")]

    def support_conflicts(self) -> List[Dict[str, object]]:
        """Records NOT marked support whose molecule is marked support elsewhere in the task.

        THE DEFECT THIS NAMES. Exclusion used to be per record: ``[r for r in references if not
        r.get("support")]``. Duplicating a reference and marking only one copy ``support`` left the
        other copy fully eligible, so a compound the model had been served could be scored as a
        perfect recovery -- and the duplicate row looks innocuous in a card, because a programme
        genuinely does carry one compound under several measurement records.

        Resolution chosen: EXCLUDE THE MOLECULE GLOBALLY WITHIN THE TASK, and report the conflict
        here rather than raising on it. The alternative, rejecting a card with conflicting
        membership, was considered and rejected: "support" is a claim about what the model was
        SHOWN, and if any record of compound X was served then the model saw compound X, whatever
        the other records say. Exclusion is therefore not merely the safe reading, it is the
        logically correct one -- and it keeps working on the legitimate card shape where one
        compound carries two measurement records of which only one is served. The failure mode of
        excluding is a slightly smaller reference set, visibly counted; the failure mode of not
        excluding is a shown compound inflating the headline recovery number.
        """
        out = []
        for r in self.references:
            if r.get("support"):
                continue
            k = mol_key(str(r.get("smiles") or "")).key
            if k is not None and k in self.task_support_keys:
                out.append(r)
        return out

    def recovery_references(self) -> List[Dict[str, object]]:
        """Every reference eligible to be RECOVERED, excluding support MOLECULES by canonical key.

        Canonical identity, never string equality: the same molecule written two ways is one
        molecule, and a card that spells a support compound differently in a second row has not
        thereby made it recoverable. The canonicalisation is ``molkey.mol_key``, the same one the
        cascade's pose-identity check and the echo check already use -- one standardisation
        policy, not three.
        """
        out = []
        for r in self.references:
            if r.get("support"):
                continue
            k = mol_key(str(r.get("smiles") or "")).key
            if k is not None and k in self.task_support_keys:
                continue
            out.append(r)
        return out

    def measured_analogues(self) -> List[Dict[str, object]]:
        """Retrospective protocol: eligible analogues carrying a measurement.

        Chronology plays no part. ``published`` is not read, not required and not inferred; a
        reference without a date is scored exactly like one with it. Analogues with no measurement
        at all are excluded from the outcome partition and reported as evidence coverage, because
        an analogue with nothing measured cannot be improved, unsuccessful OR unknown-given-
        comparable-evidence; it is simply not part of this question.
        """
        return [r for r in self.recovery_references()
                if isinstance(r.get("measurement"), dict)]

    def _dated(self):
        for r in self.recovery_references():
            d = r.get("published")
            if d is None:
                continue
            yield (date.fromisoformat(d) if isinstance(d, str) else d), r

    def prospective_references(self) -> List[Dict[str, object]]:
        """Successors published AFTER ``as_of``: the hidden answers of a chronological replay.

        THIS IS THE POINT OF THE REPLAY. Standing at the cutoff, the question is what the
        programme went on to discover. Those compounds are by definition published later.

        An earlier version treated a later successor as "hindsight" and dropped it from scoring,
        which inverted the experiment: the only things left to score against were compounds
        already known at the cutoff, so a model was rewarded for reproducing what it could have
        been told and could never be credited for anticipating anything. The date restriction
        belongs on the INPUTS, not on the references.

        These must never appear in model inputs -- `assert_no_hindsight` enforces that side.
        """
        return [r for d, r in self._dated() if d > self.as_of]

    def contemporaneous_references(self) -> List[Dict[str, object]]:
        """Compounds already published at ``as_of``: retrospective recovery, a WEAKER test.

        Reported separately and never pooled with the prospective set. Recovering something the
        literature had already disclosed is recall of the known, not anticipation, and summing
        the two would let the easy half carry the hard half.
        """
        return [r for d, r in self._dated() if d <= self.as_of]

    def eligible_references(self) -> List[Dict[str, object]]:
        """Deprecated alias retained so existing callers keep their meaning explicit."""
        return self.contemporaneous_references()

    def categorised_references(self) -> Dict[str, List[Dict[str, object]]]:
        """The four categories plus unknown, as reference lists.

        ``known`` and ``future`` come from the dates alone. ``improved``, ``unsuccessful`` and
        ``unknown`` partition ``future`` by experimental evidence against the frozen criterion.
        Each list is returned in full so the report can state its own denominator rather than
        inheriting another category's.
        """
        if self.protocol == PROTOCOL_RETROSPECTIVE:
            # No chronological category exists here, so none is returned -- a caller that wants
            # 'future' from a retrospective step gets a KeyError rather than a misleading [].
            out: Dict[str, List[Dict[str, object]]] = {
                RECOVERY_IMPROVED: [], RECOVERY_UNSUCCESSFUL: [], RECOVERY_UNKNOWN: []}
            for r in self.measured_analogues():
                cat, _reason = classify_outcome(r, self.baseline_measurement,
                                                self.improvement_criterion)
                out[cat].append(r)
            return out
        known = self.contemporaneous_references()
        future = self.prospective_references()
        out = {
            RECOVERY_KNOWN: list(known), RECOVERY_FUTURE: list(future),
            RECOVERY_IMPROVED: [], RECOVERY_UNSUCCESSFUL: [], RECOVERY_UNKNOWN: [],
        }
        for r in future:
            cat, _reason = classify_outcome(r, self.baseline_measurement,
                                            self.improvement_criterion)
            out[cat].append(r)
        return out

    def outcome_reasons(self) -> List[Dict[str, object]]:
        """Why each future successor landed where it did; written into the report detail."""
        rows = []
        population = (self.measured_analogues()
                      if self.protocol == PROTOCOL_RETROSPECTIVE
                      else self.prospective_references())
        for r in population:
            cat, reason = classify_outcome(r, self.baseline_measurement,
                                           self.improvement_criterion)
            row = {"smiles": r.get("smiles"), "category": cat, "reason": reason}
            if self.protocol == PROTOCOL_CHRONOLOGICAL:
                # Printed only where it MEANS something. A retrospective row carrying
                # "published: None" invites a reader to supply the ordering themselves.
                row["published"] = str(r.get("published"))
            rows.append(row)
        return rows


@dataclass(frozen=True)
class StepScore:
    step_id: str
    programme: str
    n_generated: int
    n_unique: int
    n_echo: int
    n_references: int
    hit: Optional[bool]
    best_rank: Optional[int]
    na_reason: Optional[str] = None

    def as_row(self) -> Dict[str, object]:
        return asdict(self)


def load_programme_card(path: str) -> Dict[str, object]:
    """Load a frozen programme card. Cards are configuration, never derived from predictions."""
    with open(path) as fh:
        card = json.load(fh)
    for required in ("programme", "steps"):
        if required not in card:
            raise ProgrammeError(f"programme card {path} is missing '{required}'")
    if card.get("programme") == "ZAP70":
        anchor = str(card.get("anchor_residue", "")).upper()
        if anchor and anchor != ZAP70_ANCHOR_RESIDUE:
            raise ProgrammeError(
                f"ZAP70 card declares anchor {anchor!r}; the canonical anchor is "
                f"{ZAP70_ANCHOR_RESIDUE}. Anything labelled Cys560 predates the May-2026 fix "
                "and must not be scored.")
    return card


def build_criterion(spec: Optional[Dict[str, object]]) -> Optional[ImprovementCriterion]:
    """Build the frozen improvement criterion, or None when none was prespecified.

    None is a legitimate state and is NOT an error: a programme card may simply not have declared
    what an improvement is. The consequence is that every future outcome is reported as unknown,
    which is the honest reading -- not that improvement is assumed.
    """
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise ProgrammeError("improvement_criterion must be an object")
    known = {"endpoint", "direction", "min_fold_change", "require_same_assay",
             "require_same_units", "prespecified_on"}
    unknown = sorted(set(spec) - known)
    if unknown:
        raise ProgrammeError(
            f"improvement_criterion carries unknown field(s) {unknown}; the criterion is frozen "
            f"configuration and an unrecognised field is silently ignored rather than applied.")
    return ImprovementCriterion(**{k: v for k, v in spec.items() if k in known})


def build_steps(card: Dict[str, object]) -> List[ProgrammeStep]:
    criterion = build_criterion(card.get("improvement_criterion"))
    card_protocol = str(card.get("protocol") or PROTOCOL_CHRONOLOGICAL)
    if card_protocol not in PROTOCOLS:
        raise ProgrammeError(
            f"programme card declares protocol {card_protocol!r}; it must be one of {PROTOCOLS}. "
            f"The protocol decides whether chronology is the experiment or plays no part, and a "
            f"card that does not say cannot be scored either way.")
    # TASK-WIDE, collected across EVERY step before any step is built: a molecule served at one
    # decision point was served, and cannot become a recovery target at another. Scoped to the
    # programme card because that is the task.
    task_support: set = set()
    for _s in card["steps"]:
        for _r in (_s.get("references") or []):
            if _r.get("support"):
                _k = mol_key(str(_r.get("smiles") or "")).key
                if _k is not None:
                    task_support.add(_k)
    task_support_keys = frozenset(task_support)

    steps: List[ProgrammeStep] = []
    for s in card["steps"]:
        protocol = str(s.get("protocol") or card_protocol)
        if protocol not in PROTOCOLS:
            raise ProgrammeError(
                f"step {s.get('step_id')!r} declares protocol {protocol!r}; must be one of "
                f"{PROTOCOLS}")
        as_of = s.get("as_of")
        if protocol == PROTOCOL_CHRONOLOGICAL and as_of is None:
            raise ProgrammeError(
                f"step {s.get('step_id')!r} has no as_of date; without it a later compound can be "
                "scored as if it were available, which is hindsight. Declare protocol "
                f"'{PROTOCOL_RETROSPECTIVE}' if this programme has no usable chronology -- the "
                "retrospective protocol never falls back to a synthesised order.")
        if protocol == PROTOCOL_RETROSPECTIVE and as_of is not None:
            raise ProgrammeError(
                f"step {s.get('step_id')!r} declares protocol '{PROTOCOL_RETROSPECTIVE}' AND an "
                f"as_of date. The retrospective protocol has no cutoff and reads no date, so a "
                f"date here can only mislead a reader into thinking one was applied. Remove the "
                f"as_of, or declare chronological replay and mean it.")
        if isinstance(as_of, str):
            as_of = date.fromisoformat(as_of)
        refs = list(s.get("references", []))
        for r in refs:
            asserted = sorted(f for f in ASSERTED_OUTCOME_FIELDS if f in r)
            if asserted:
                raise ProgrammeError(
                    f"step {s.get('step_id')!r}: reference {r.get('smiles')!r} asserts its own "
                    f"outcome via {asserted}. Improvement is DERIVED from comparable experimental "
                    f"evidence (same endpoint, same assay, both values) against a prespecified "
                    f"criterion -- supply 'measurement' on the reference and "
                    f"'baseline_measurement' on the step, plus 'improvement_criterion' on the "
                    f"card. A supplied verdict makes the criterion decorative and cannot be "
                    f"checked against anything.")
        steps.append(ProgrammeStep(
            step_id=str(s["step_id"]), programme=str(card["programme"]),
            parent_smiles=str(s["parent_smiles"]), as_of=as_of, protocol=protocol,
            target_chembl=s.get("target_chembl") or card.get("target_chembl"),
            anchor_residue=(s.get("anchor_residue") or card.get("anchor_residue")),
            references=refs,
            baseline_measurement=_measurement(s.get("baseline_measurement"),
                                              f"step {s.get('step_id')!r} baseline"),
            task_support_keys=task_support_keys,
            improvement_criterion=(build_criterion(s.get("improvement_criterion"))
                                   if s.get("improvement_criterion") is not None else criterion)))
    return steps


def is_echo(generated: str, parent: str) -> bool:
    """Is this proposal just the input returned?

    Compared on canonical keys, so a re-ordered or differently-written SMILES for the same
    molecule is still an echo. This check exists because echoing the input was the single most
    common output of the covalent-programme runs.
    """
    g = mol_key(generated).key
    p = mol_key(parent).key
    if g is None or p is None:
        return False
    return g == p


def score_step(step: ProgrammeStep, generated: Sequence[str], k: Optional[int] = None,
               mode: str = "prospective") -> StepScore:
    """Score one programme step at budget k.

    Echoes are removed before scoring: a proposal identical to the parent is not a design.

    ``mode`` selects which reference set, and they are NEVER combined:

      * "known"        - already published at the cutoff. Recovery of the known, the weaker test.
      * "future"       - published after the cutoff. Chronological eligibility ONLY: a later
                         compound is not thereby a better one.
      * "improved"     - future AND comparable evidence meets the prespecified criterion.
      * "unsuccessful" - future AND comparable evidence fails it.
      * "unknown"      - future, evidence does not settle it. Scored so the category has a
                         visible denominator; never folded into either outcome arm.

    "retrospective" and "prospective" remain as aliases of "known" and "future" for callers
    written against the previous two-arm interface, with the SAME meaning they always had: dates.
    """
    aliases = {"retrospective": RECOVERY_KNOWN, "prospective": RECOVERY_FUTURE}
    mode = aliases.get(mode, mode)
    if mode not in RECOVERY_CATEGORIES:
        raise ValueError(f"mode must be one of {RECOVERY_CATEGORIES} (or the legacy aliases "
                         f"'prospective'/'retrospective'), got {mode!r}")
    if mode not in step.categories:
        raise ProgrammeError(
            f"step {step.step_id!r} runs protocol {step.protocol!r} and has no {mode!r} category. "
            f"Its categories are {list(step.categories)}. 'known' and 'future' are chronology, "
            f"and a retrospective run has no cutoff to be before or after -- scoring one would "
            f"report a date comparison that was never made.")
    cats = step.categorised_references()
    refs = cats[mode]
    empty_reason = {
        RECOVERY_KNOWN: "no reference compound existed at this step's as_of date",
        RECOVERY_FUTURE: "no successor was published after this step's as_of date",
        RECOVERY_IMPROVED: ("no successor has comparable experimental evidence meeting the "
                            "prespecified improvement criterion"),
        RECOVERY_UNSUCCESSFUL: ("no successor has comparable experimental evidence failing the "
                                "prespecified improvement criterion"),
        RECOVERY_UNKNOWN: "every future successor's outcome is settled by comparable evidence",
    }[mode]
    if step.protocol == PROTOCOL_RETROSPECTIVE:
        empty_reason = {
            RECOVERY_IMPROVED: ("no measured analogue has comparable evidence meeting the "
                                "prespecified improvement criterion"),
            RECOVERY_UNSUCCESSFUL: ("no measured analogue has comparable evidence failing the "
                                    "prespecified improvement criterion"),
            RECOVERY_UNKNOWN: ("every measured analogue's outcome is settled by comparable "
                               "evidence"),
        }[mode]
    attempts = list(generated)[:k] if k else list(generated)

    n_echo = sum(1 for g in attempts if is_echo(g, step.parent_smiles))
    seen: Set[str] = set()
    uniq: List[str] = []
    for g in attempts:
        if is_echo(g, step.parent_smiles):
            continue
        key = mol_key(g).key
        if key is None or key in seen:
            continue
        seen.add(key)
        uniq.append(key)

    if not refs:
        return StepScore(step.step_id, step.programme, len(attempts), len(uniq), n_echo, 0,
                         hit=None, best_rank=None,
                         na_reason=empty_reason)

    ref_keys = {mol_key(str(r["smiles"])).key for r in refs if r.get("smiles")}
    ref_keys.discard(None)
    if not ref_keys:
        return StepScore(step.step_id, step.programme, len(attempts), len(uniq), n_echo, 0,
                         hit=None, best_rank=None,
                         na_reason="no reference compound could be canonicalised")

    best = None
    for i, key in enumerate(uniq, start=1):
        if key in ref_keys:
            best = i
            break
    return StepScore(step.step_id, step.programme, len(attempts), len(uniq), n_echo,
                     len(ref_keys), hit=best is not None, best_rank=best)


def echo_rate(scores: Sequence[StepScore]) -> Optional[float]:
    """Fraction of all attempts that were the input returned.

    Reported with every programme result: a high hit rate alongside a high echo rate means the
    model is copying, not designing.
    """
    tot = sum(s.n_generated for s in scores)
    if tot == 0:
        return None
    return sum(s.n_echo for s in scores) / tot


def summarise(scores: Sequence[StepScore]) -> Dict[str, object]:
    scored = [s for s in scores if s.hit is not None]
    na = [s for s in scores if s.hit is None]
    return {
        "steps": len(scores),
        "scored": len(scored),
        "na": len(na),
        "na_reasons": sorted({s.na_reason for s in na if s.na_reason}),
        "hits": sum(1 for s in scored if s.hit),
        "hit_rate": (sum(1 for s in scored if s.hit) / len(scored)) if scored else None,
        "echo_rate": echo_rate(scores),
        "total_attempts": sum(s.n_generated for s in scores),
        "total_echoes": sum(s.n_echo for s in scores),
    }


def assert_no_hindsight(steps: Iterable[ProgrammeStep]) -> Dict[str, int]:
    """Per step, how many references must be WITHHELD FROM MODEL INPUTS as post-dated.

    The date restriction applies to inputs, not to scoring. These post-dated successors ARE the
    prospective references; what must never happen is showing one to the model. This function
    therefore counts the withholding obligation, and a non-zero count is normal and expected --
    a step with no later successor has nothing to predict.

    Reported rather than raised: the caller assembling prompts is responsible for honouring it.
    """
    out = {}
    for s in steps:
        if s.protocol == PROTOCOL_RETROSPECTIVE:
            # No date to post-date, but the obligation is the same in substance: the analogues
            # being scored for recovery must not be among the compounds served to the model. Only
            # the SUPPORT compounds may be shown.
            out[s.step_id] = len(s.measured_analogues())
        else:
            out[s.step_id] = len(s.prospective_references())
    return out


def check_mol1_split(split_declaration: Dict[str, object]) -> None:
    """Refuse a ZAP70 Mol1 evaluation on an unverified split.

    The project's earlier 0.469 MAE came from one_leg pair leakage worth 0.163 MAE and is not
    reproducible. Scoring Mol1 without an explicit leakage check would invite that number back.
    """
    if not split_declaration.get("leakage_checked"):
        raise ProgrammeError(
            "ZAP70 Mol1 refuses to score on a split that is not declared leakage_checked: the "
            f"retracted {ZAP70_RETRACTED_MAE} MAE came from pair leakage, and the honest rebuild "
            f"is {ZAP70_HONEST_BASELINE_MAE}.")
    if split_declaration.get("allows_one_leg_pairs"):
        raise ProgrammeError(
            "this split allows one_leg pairs, the exact leakage that produced the retracted "
            f"{ZAP70_RETRACTED_MAE} MAE. Refusing to score.")
