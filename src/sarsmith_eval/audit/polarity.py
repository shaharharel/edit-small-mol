"""Endpoint polarity: which numerical direction is biologically DESIRABLE.

This is deliberately separate from numerical direction. `IC50 100 -> 10` and
`pIC50 7 -> 8` are the same improvement expressed as opposite numerical
directions, and conflating the two axes is exactly the error this audit exists
to find. An endpoint whose polarity is not established returns UNKNOWN, which
propagates to an indeterminate verdict rather than a guess.
"""
from __future__ import annotations

import re
from enum import Enum
from typing import Optional


class Polarity(str, Enum):
    LOWER_BETTER = "lower_better"
    HIGHER_BETTER = "higher_better"
    UNKNOWN = "unknown"
    CONTEXT_DEPENDENT = "context_dependent"


# Matched against a lowercased endpoint string. Order matters: the p-scale and
# "selectivity" checks must beat the bare potency check, because `pIC50` and
# `IC50 selectivity ratio` both contain `ic50`.
_P_SCALE = re.compile(r"\bp(ic50|ec50|ki|kd|kb|a2|d2|gi50)\b|\bpotency\s*\(p", re.I)
_LOG_SCALE = re.compile(r"\blog\s*(1/|\()?\s*(ic50|ec50|ki|kd)\b", re.I)

_LOWER_BETTER = (
    r"\bic\s*50\b", r"\bec\s*50\b", r"\bki\b", r"\bkd\b", r"\bkm\b", r"\bic90\b",
    r"\bmic\b", r"\bmbc\b", r"\bgi\s*50\b", r"\bcc\s*50\b", r"\bld\s*50\b",
    r"\btd\s*50\b", r"\bec\s*90\b", r"\bapparent\s+ki\b", r"\bkiapp\b",
    r"\bclearance\b", r"\bcl\b", r"\bcl_?int\b", r"\bintrinsic\s+clearance\b",
    r"\bhepatic\s+extraction\b", r"\befflux\s+ratio\b", r"\bherg\b",
    r"\bcytotox", r"\btoxicity\b", r"\bhemolysis\b", r"\bplasma\s+protein\s+binding\b",
    r"\bppb\b", r"\blipophilicity\b", r"\bmolecular\s+weight\b", r"\btpsa\b",
    r"\bkinact\s*/?\s*ki\s*ratio\s+denominator\b",
)

_HIGHER_BETTER = (
    r"%\s*inhibition", r"\binhibition\s*\(%\)", r"\bpercent\s+inhibition\b",
    r"\bselectivity\b", r"\bselectivity\s+(index|ratio)\b", r"\bfold\s+selectivity\b",
    r"\bsolubility\b", r"\bpermeability\b", r"\bpapp\b", r"\bcaco-?2\b",
    r"\bbioavailability\b", r"\b%\s*f\b", r"\bauc\b", r"\bcmax\b",
    r"\bhalf-?life\b", r"\bt\s*1/2\b", r"\bt½\b", r"\bmrt\b",
    r"\bstability\b", r"\bmicrosomal\s+stability\b", r"\bremaining\b",
    r"\befficacy\b", r"\bemax\b", r"\bkinact\b", r"\bkinact\s*/\s*ki\b",
    r"\byield\b", r"\bligand\s+efficiency\b", r"\ble\b", r"\blipe\b",
    r"\bqed\b", r"\boccupancy\b", r"\bexposure\b", r"\btarget\s+engagement\b",
    r"\bsurvival\b", r"\bthermal\s+shift\b", r"\b[dΔ]tm\b",
)

# Endpoints whose desirable direction genuinely depends on the programme's
# objective. Never guess these.
_CONTEXT = (
    r"\blog\s*p\b", r"\blog\s*d\b", r"\bclog\s*p\b", r"\bph\b",
    r"\bbrain\s*[:/]\s*plasma\b", r"\bkp\b", r"\bvd\b",
    r"\bvolume\s+of\s+distribution\b", r"\bhill\s+(slope|coefficient)\b",
)


def endpoint_polarity(endpoint: Optional[str], units: Optional[str] = None) -> Polarity:
    """Return which numerical direction is desirable for this endpoint."""
    if not endpoint or not isinstance(endpoint, str):
        return Polarity.UNKNOWN
    e = endpoint.lower()

    # p-scale and log(1/K) invert the underlying potency measure.
    if _P_SCALE.search(e) or _LOG_SCALE.search(e):
        return Polarity.HIGHER_BETTER

    # A ratio BUILT from a potency measure is higher-better even though it
    # contains a lower-better token.
    if re.search(r"\b(selectivity|fold|ratio|window|index)\b", e) and re.search(
        r"\bic\s*50\b|\bec\s*50\b|\bki\b|\bkd\b", e
    ):
        return Polarity.HIGHER_BETTER

    for pat in _CONTEXT:
        if re.search(pat, e):
            return Polarity.CONTEXT_DEPENDENT

    hi = any(re.search(p, e) for p in _HIGHER_BETTER)
    lo = any(re.search(p, e) for p in _LOWER_BETTER)
    if hi and not lo:
        return Polarity.HIGHER_BETTER
    if lo and not hi:
        return Polarity.LOWER_BETTER
    if hi and lo:
        # e.g. "IC50 shift / stability" — two polarity signals, no safe call.
        return Polarity.UNKNOWN
    return Polarity.UNKNOWN
