"""Recomputation of the three silent-error classes.

Silent = passes the frozen checker. The checker validates enum membership and
never recomputes anything from the values, so each of these can enter the
dataset looking perfectly well-formed:

  1. observed_direction contradicts its own numbers.
  2. objective_met contradicts its own objective arithmetic.
  3. a pair names the wrong parent.

Classes 1 and 2 are decidable from recorded values under stated conditions.
Class 3 is NOT decidable by arithmetic and is handled elsewhere: this module
only supplies corroboration signals for it, never a verdict.

Every function here returns a verdict plus the reason it reached it, and
prefers INDETERMINATE to a guess.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Optional, Sequence

from .polarity import Polarity, endpoint_polarity
from .values import MU_CODEPOINTS, Measurement, parse_measurement, to_nanomolar


class Direction(str, Enum):
    INCREASE = "increase"
    DECREASE = "decrease"
    UNCHANGED = "unchanged"


class Verdict(str, Enum):
    AGREES = "agrees"
    CONTRADICTS = "contradicts"
    INDETERMINATE = "indeterminate"


@dataclass
class DirectionAudit:
    recorded: Optional[str]
    derived: Optional[str] = None
    verdict: Verdict = Verdict.INDETERMINATE
    reason: str = ""
    before: Optional[Measurement] = None
    after: Optional[Measurement] = None
    relative_change: Optional[float] = None
    unit_harmonised_to: Optional[str] = None


def _norm_unit(u):
    """Compare units ignoring the two different micro codepoints and case."""
    if not u or not isinstance(u, str):
        return None
    x = u.strip()
    for mu in MU_CODEPOINTS:
        x = x.replace(mu, "u")
    return x.lower().replace(" ", "")


# Treat a difference below this fraction as "unchanged" only when the recorded
# value says unchanged; never to overturn a recorded increase/decrease.
_UNCHANGED_TOL = 1e-9


def audit_direction(
    value_before: Optional[str],
    value_after: Optional[str],
    recorded_direction: Optional[str],
    *,
    units: Optional[str] = None,
) -> DirectionAudit:
    """Recompute the NUMERICAL direction and compare it to what was recorded.

    This is the numerical axis only. Whether the change is an improvement is a
    separate question answered by endpoint polarity.
    """
    b = parse_measurement(value_before)
    a = parse_measurement(value_after)
    out = DirectionAudit(recorded=recorded_direction, before=b, after=a)

    if not b.ok or not a.ok:
        out.reason = f"unparseable_before={b.reason or 'ok'},after={a.reason or 'ok'}"
        return out

    # Two values of different MEASUREMENT KINDS do not share a numerical axis.
    # `20% @ 10 uM` versus `4980 nM` is a percent inhibition against an IC50;
    # comparing them yields a meaningless direction either way.
    if b.kind != a.kind:
        out.reason = f"mixed_measurement_kind_{b.kind}_vs_{a.kind}"
        return out

    # Values carrying their own units must be put on one scale before being
    # compared. `15 nM -> 2.2 uM` is an INCREASE; reading the bare numbers says
    # decrease. Convert when both are concentrations, refuse otherwise.
    bu = b.inline_unit or units
    au = a.inline_unit or units
    if b.inline_unit or a.inline_unit:
        if _norm_unit(bu) != _norm_unit(au):
            cb = to_nanomolar(b.value, bu)
            ca = to_nanomolar(a.value, au)
            if cb is None or ca is None:
                out.reason = f"inline_unit_mismatch_{bu}_vs_{au}"
                return out
            b = replace(b, value=cb)
            a = replace(a, value=ca)
            out.before, out.after = b, a
            out.unit_harmonised_to = "nM"

    # Censoring: a bound can still decide a direction when the bound and the
    # exact value cannot overlap, e.g. 5 -> >50 is an increase whatever the
    # true value is. When they can overlap, refuse.
    if b.censored or a.censored:
        decided = _direction_from_bounds(b, a)
        if decided is None:
            out.reason = "censored_bounds_overlap"
            return out
        out.derived = decided.value
    elif b.is_interval or a.is_interval:
        lo_b, hi_b = b.interval or (b.value, b.value)
        lo_a, hi_a = a.interval or (a.value, a.value)
        if lo_a > hi_b:
            out.derived = Direction.INCREASE.value
        elif hi_a < lo_b:
            out.derived = Direction.DECREASE.value
        else:
            out.reason = "interval_overlap"
            return out
    else:
        if a.value > b.value:
            out.derived = Direction.INCREASE.value
        elif a.value < b.value:
            out.derived = Direction.DECREASE.value
        else:
            out.derived = Direction.UNCHANGED.value

    if b.value not in (None, 0) and a.value is not None:
        try:
            out.relative_change = (a.value - b.value) / abs(b.value)
        except ZeroDivisionError:
            out.relative_change = None

    if recorded_direction is None:
        out.verdict = Verdict.INDETERMINATE
        out.reason = "no_recorded_direction"
        return out

    rec = str(recorded_direction).strip().lower()
    if rec == out.derived:
        out.verdict = Verdict.AGREES
        out.reason = "numerical_match"
    elif rec == Direction.UNCHANGED.value or out.derived == Direction.UNCHANGED.value:
        # "unchanged" is a judgement about meaningfulness, not strict equality:
        # an annotator may call 11.4 -> 11.5 unchanged. Do not overturn it.
        out.verdict = Verdict.INDETERMINATE
        out.reason = "unchanged_is_a_tolerance_judgement"
    else:
        out.verdict = Verdict.CONTRADICTS
        out.reason = f"recorded_{rec}_but_values_give_{out.derived}"
    return out


def _direction_from_bounds(b: Measurement, a: Measurement) -> Optional[Direction]:
    """Decide a direction from censored bounds, or None if they can overlap."""
    # Represent each side as the interval of values it admits.
    def span(m: Measurement):
        if m.censor in (">", ">="):
            return (m.value, float("inf"))
        if m.censor in ("<", "<="):
            return (float("-inf"), m.value)
        if m.interval:
            return m.interval
        return (m.value, m.value)

    lo_b, hi_b = span(b)
    lo_a, hi_a = span(a)
    if lo_a > hi_b:
        return Direction.INCREASE
    if hi_a < lo_b:
        return Direction.DECREASE
    return None


@dataclass
class ObjectiveAudit:
    recorded: Optional[bool]
    derived: Optional[bool] = None
    verdict: Verdict = Verdict.INDETERMINATE
    reason: str = ""
    polarity: str = Polarity.UNKNOWN.value


_THRESHOLD = re.compile(
    r"(?:<|>|≤|≥|below|under|above|over|better\s+than|at\s+least|"
    r"no\s+(?:more|less)\s+than|single[- ]digit|sub-?(?:nanomolar|micromolar))",
    re.I,
)
_MAINTENANCE = re.compile(
    r"\b(maintain|retain|preserve|without\s+(?:loss|compromis|sacrific)|"
    r"while\s+(?:keeping|retaining)|comparable|equipotent)\b",
    re.I,
)
_MULTI = re.compile(r"\b(and|while|both|simultaneously|balance|alongside)\b", re.I)


def audit_objective_met(
    recorded_objective_met: Optional[bool],
    *,
    objective_text: Optional[str],
    endpoint: Optional[str],
    desired_direction: Optional[str],
    direction: DirectionAudit,
    n_objective_endpoints: int = 1,
) -> ObjectiveAudit:
    """Recompute objective_met ONLY where the decision is unambiguous.

    Refuses (INDETERMINATE) for thresholds, maintenance objectives, multiple
    objectives, uncertainty, unknown polarity and undecidable directions. The
    point is to find verdicts that contradict their own arithmetic, not to
    re-adjudicate medicinal chemistry.
    """
    pol = endpoint_polarity(endpoint)
    out = ObjectiveAudit(recorded=recorded_objective_met, polarity=pol.value)

    if recorded_objective_met is None:
        out.reason = "no_recorded_verdict"
        return out
    if direction.derived is None:
        out.reason = f"direction_undecidable:{direction.reason}"
        return out
    if direction.derived == Direction.UNCHANGED.value:
        out.reason = "unchanged_requires_a_tolerance_judgement"
        return out

    obj = objective_text or ""
    if _THRESHOLD.search(obj):
        out.reason = "objective_states_a_threshold_absolute_value_governs"
        return out
    if _MAINTENANCE.search(obj):
        out.reason = "maintenance_objective_requires_a_tolerance"
        return out
    if n_objective_endpoints > 1 or (obj and _MULTI.search(obj)):
        out.reason = "multiple_objectives_one_endpoint_cannot_settle_it"
        return out

    # Establish the desirable numerical direction, preferring the annotator's
    # own recorded desired_direction over our polarity table.
    want: Optional[str] = None
    if desired_direction and str(desired_direction).strip().lower() in {
        d.value for d in Direction
    }:
        want = str(desired_direction).strip().lower()
    elif pol is Polarity.LOWER_BETTER:
        want = Direction.DECREASE.value
    elif pol is Polarity.HIGHER_BETTER:
        want = Direction.INCREASE.value
    else:
        out.reason = f"polarity_{pol.value}_and_no_desired_direction"
        return out

    if want == Direction.UNCHANGED.value:
        out.reason = "desired_direction_unchanged_is_a_maintenance_objective"
        return out

    out.derived = direction.derived == want
    if bool(recorded_objective_met) == out.derived:
        out.verdict = Verdict.AGREES
        out.reason = "verdict_matches_its_own_arithmetic"
    else:
        out.verdict = Verdict.CONTRADICTS
        out.reason = (
            f"recorded_{recorded_objective_met}_but_{direction.derived}"
            f"_against_desired_{want}_gives_{out.derived}"
        )
    return out


@dataclass
class ParentSignals:
    """Corroboration for a pair's parent, NEVER a verdict.

    The directive is explicit that arithmetic alone cannot establish parent
    correctness. This collects the independent signals that can, so a human can
    adjudicate: repeated measurements of the same label within one paper and
    assay, the pair's own evidence reference, duplicate readings of the paper,
    and independently matched ChEMBL assay records.
    """

    pair_uid: Optional[str] = None
    parent_label: Optional[str] = None
    repeated_measurement_agrees: Optional[bool] = None
    n_repeated_measurements: int = 0
    evidence_names_parent: Optional[bool] = None
    duplicate_reading_agrees: Optional[bool] = None
    chembl_assay_agrees: Optional[bool] = None
    notes: list = field(default_factory=list)

    @property
    def corroboration_count(self) -> int:
        return sum(
            1
            for v in (
                self.repeated_measurement_agrees,
                self.evidence_names_parent,
                self.duplicate_reading_agrees,
                self.chembl_assay_agrees,
            )
            if v is True
        )

    @property
    def contradiction_count(self) -> int:
        return sum(
            1
            for v in (
                self.repeated_measurement_agrees,
                self.evidence_names_parent,
                self.duplicate_reading_agrees,
                self.chembl_assay_agrees,
            )
            if v is False
        )
