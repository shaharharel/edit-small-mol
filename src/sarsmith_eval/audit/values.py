"""Parsing of recorded measurement strings.

Design rule: REFUSE rather than guess. A wrong float here becomes a wrong
"correction" in the audit output, which is worse than no audit at all — it would
overwrite a correct human reading with machine noise. Every refusal carries a
reason so the audit can report what it could not assess, separately from what it
assessed and found clean.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Optional, Tuple

# Codepoints these PDFs actually use, learned from the corpus itself.
MINUS_SIGNS = "−"            # U+2212 MINUS SIGN
DASHES = "–—‐‑"  # en/em dash, hyphens
PM_TOKENS = ("±", "+/-", "+-", "\u0003")  # U+0003 substitutes for ± in some packets
MU_CODEPOINTS = ("μ", "µ")  # GREEK SMALL MU and MICRO SIGN

_NON_NUMERIC = {
    "nt", "nd", "n.d.", "n.d", "na", "n/a", "n.a.", "ns", "n.s.",
    "not tested", "not determined", "not active", "inactive", "active",
    "weak", "strong", "trace", "none", "-", "--", "—", "–",
}

_NUM = r"[+-]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|[+-]?\d*\.?\d+"


@dataclass
class Measurement:
    """One parsed measurement.

    `value` is the single number to compare on. For an interval it is the
    midpoint, and `is_interval` is set so callers can refuse to draw a
    direction from it when the intervals overlap.
    """

    raw: Optional[str]
    value: Optional[float] = None
    dispersion: Optional[float] = None
    censored: bool = False
    censor: Optional[str] = None
    interval: Optional[Tuple[float, float]] = None
    reason: Optional[str] = None
    inline_unit: Optional[str] = None
    kind: str = "absolute"  # or "percent_at_concentration" / "percent"

    @property
    def ok(self) -> bool:
        return self.value is not None

    @property
    def is_interval(self) -> bool:
        return self.interval is not None


# A number carrying its own unit, e.g. `15 ± 4 nM` or `0.54 μM`. Captured so
# the comparison layer can refuse or convert when the two sides disagree.
_INLINE_UNIT = re.compile(
    r"(?P<u>pM|nM|μM|µM|uM|mM|M|μg/mL|µg/mL|ug/mL|mg/mL|g/L|"
    r"ng/mL|μg/kg|mg/kg|%)\s*$",
    re.I,
)


def _normalise(raw: str) -> str:
    s = raw.strip()
    # Strip a parenthetical (confidence interval, n=, SEM restated) before
    # anything else: `100 (95% CI 80-120)` is one value, not a range.
    s = re.sub(r"\((?:[^()]*)\)", " ", s)
    for pm in PM_TOKENS:
        s = s.replace(pm, " ± ")
    s = s.replace("±±", "±")
    return s.strip()


def _to_float(tok: str) -> Optional[float]:
    tok = tok.replace(",", "").strip()
    if tok in {"", "+", "-"}:
        return None
    try:
        return float(tok)
    except ValueError:
        return None


def parse_measurement(raw: Optional[str]) -> Measurement:
    """Parse a recorded value string, or refuse with a reason."""
    if raw is None:
        return Measurement(raw, reason="missing")
    if not isinstance(raw, str):
        try:
            return Measurement(str(raw), value=float(raw))
        except (TypeError, ValueError):
            return Measurement(None, reason="unparseable_type")

    s0 = raw.strip()
    if not s0:
        return Measurement(raw, reason="empty")
    if s0.lower().strip(". ") in _NON_NUMERIC or s0.lower() in _NON_NUMERIC:
        return Measurement(raw, reason="non_numeric_token")
    # `>>100` and `<<1` state an order of magnitude, not a bound we can compare.
    if ">>" in s0 or "<<" in s0:
        return Measurement(raw, reason="open_ended_comparator")
    if re.search(r"\b(ca|approx|about|several|many)\b", s0, re.I):
        return Measurement(raw, reason="qualitative_hedge")

    # `37% @ 10 µM` is a percent inhibition at a fixed dose, a different kind of
    # measurement from an IC50. Record the kind so the comparison layer can
    # refuse to put the two on one axis.
    kind = "absolute"
    if re.search(r"(?:@|\bat\b)\s*[\d.]+\s*(?:pM|nM|\u03bcM|\u00b5M|uM|mM|M|\u03bcg|mg)",
                 s0, re.I):
        kind = "percent_at_concentration"
    elif "@" in s0 and "%" in s0:
        kind = "percent_at_concentration"
    elif s0.strip().endswith("%"):
        kind = "percent"

    s = _normalise(s0)
    s = unicodedata.normalize("NFKC", s)
    # European thousands separator written as a space: `37 000`, `2 400`.
    # Join only digit-groups of exactly three, so `37 0001` is left alone.
    s = re.sub(r"(?<=\d)[\u00a0 ](?=\d{3}\b)", "", s)
    # NFKC turns superscript minus into U+2212, which is a MINUS not a hyphen.
    # Normalise it before any numeric match so `10⁻⁷` parses as an exponent.
    for ch in MINUS_SIGNS:
        s = s.replace(ch, "-")

    if re.search(r"\d\s*[\u03bc\u00b5]\s*$", s):
        return Measurement(raw, reason="truncated_unit")

    inline_unit = None
    mu = _INLINE_UNIT.search(s)
    if mu:
        inline_unit = mu.group("u")
        s = s[: mu.start()].strip()
        if kind == "percent_at_concentration":
            # keep the kind; the trailing unit belongs to the dose, not the value
            inline_unit = None

    censor = None
    m = re.match(r"^\s*(>=|<=|≥|≤|>|<)\s*", s)
    if m:
        tok = m.group(1)
        censor = {"≥": ">=", "≤": "<=", ">=": ">=", "<=": "<=",
                  ">": ">", "<": "<"}[tok]
        s = s[m.end():]

    # Dispersion: value ± spread
    dispersion = None
    if "±" in s:
        head, _, tail = s.partition("±")
        dispersion = _to_float(re.sub(r"[^\d.,+-]", "", tail.split()[0])) if tail.split() else None
        # `1.2 ± 0.1 × 10⁻⁶` states ONE exponent for value and spread alike.
        # Dropping it with the tail would read the value as 1.2, not 1.2e-6.
        shared = re.search(r"[x×*]\s*10\s*\^?\s*(-?\d+)\s*$", tail)
        s = head.strip()
        if shared:
            s = f"{s} × 10^{shared.group(1)}"

    # Scientific notation written out: 1.2 × 10^3 / 2 x 10-6
    sci = re.match(
        rf"^\s*({_NUM})\s*(?:[x×*])\s*10\s*[\^]?\s*([+-]?\d+)\s*$", s, re.I
    )
    if sci:
        base, expo = _to_float(sci.group(1)), _to_float(sci.group(2))
        if base is not None and expo is not None:
            return Measurement(raw, value=base * (10.0**expo), dispersion=dispersion,
                               censored=censor is not None, censor=censor,
                               inline_unit=inline_unit, kind=kind)

    s = s.replace("%", " ").strip()

    # E-notation collides with a known OCR defect: `≤` renders as `e`, so `2e6`
    # may be scientific notation OR a mangled range `2-6`. Accept it only when
    # it cannot be a range: a decimal mantissa or a signed exponent. Refuse the
    # ambiguous form rather than pick a reading.
    enot = re.match(r"^\s*([+-]?\d*\.?\d+)[eE]([+-]?\d+)\s*$", s)
    if enot:
        mant_raw, expo_raw = enot.group(1), enot.group(2)
        unambiguous = ("." in mant_raw) or expo_raw[0] in "+-"
        if not unambiguous:
            return Measurement(raw, reason="ambiguous_e_notation_or_range")
        base, expo = _to_float(mant_raw), _to_float(expo_raw)
        if base is not None and expo is not None:
            return Measurement(raw, value=base * (10.0**expo), dispersion=dispersion,
                               censored=censor is not None, censor=censor,
                               inline_unit=inline_unit, kind=kind)

    # Interval. A leading sign belongs to the number, so only treat a dash as a
    # range separator when it sits BETWEEN two numbers.
    sep = f"[{re.escape(DASHES)}{re.escape(MINUS_SIGNS)}-]"
    rng = re.match(rf"^\s*({_NUM})\s*{sep}\s*({_NUM})\s*$", s)
    if rng:
        lo, hi = _to_float(rng.group(1)), _to_float(rng.group(2))
        if lo is not None and hi is not None and hi > lo:
            return Measurement(raw, value=(lo + hi) / 2.0, interval=(lo, hi),
                               dispersion=dispersion,
                               censored=censor is not None, censor=censor,
                               inline_unit=inline_unit, kind=kind)

    # A bare Unicode minus is a sign, not a separator.
    for ch in MINUS_SIGNS:
        s = s.replace(ch, "-")

    plain = re.match(rf"^\s*({_NUM})\s*$", s)
    if plain:
        v = _to_float(plain.group(1))
        if v is not None:
            return Measurement(raw, value=v, dispersion=dispersion,
                               censored=censor is not None, censor=censor,
                               inline_unit=inline_unit, kind=kind)

    # A `× 10…` multiplier that did not parse means the exponent is corrupt
    # (OCR turns 10⁵ into `10s`). Refuse BEFORE the permissive fallback below,
    # which would otherwise return the mantissa as if it were the value.
    # OCR also renders 10 as IO or lO in older scans, where the exponent is
    # unrecoverable; returning the mantissa alone would fabricate a value.
    if re.search(r"[x×*]\s*(?:10|[il]o)\s*\S", s, re.I):
        return Measurement(raw, reason="corrupt_scientific_notation")

    # Trailing unit glued to the number ("12.3 nM", "45 %")
    lead = re.match(rf"^\s*({_NUM})\s+\S+", s)
    if lead:
        v = _to_float(lead.group(1))
        if v is not None:
            return Measurement(raw, value=v, dispersion=dispersion,
                               censored=censor is not None, censor=censor,
                               inline_unit=inline_unit, kind=kind)

    return Measurement(raw, reason="no_number_found")


_MOLAR_SCALE = {
    "m": 1e9, "mm": 1e6, "um": 1e3, "nm": 1.0, "pm": 1e-3, "fm": 1e-6,
}


def to_nanomolar(value: Optional[float], units: Optional[str]) -> Optional[float]:
    """Convert a concentration to nM, or refuse (None) for non-concentrations."""
    if value is None or not units or not isinstance(units, str):
        return None
    u = units.strip()
    for mu in MU_CODEPOINTS:
        u = u.replace(mu, "u")
    u = unicodedata.normalize("NFKC", u).lower().replace(" ", "")
    u = u.rstrip(".")
    scale = _MOLAR_SCALE.get(u)
    if scale is None:
        return None
    return value * scale
