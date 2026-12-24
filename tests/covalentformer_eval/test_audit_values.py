"""Tests for measurement parsing used by the corpus-wide silent-error audit.

The audit's whole value rests on not mis-parsing a number. A parser that
silently returns a wrong float turns an audit into a generator of false
corrections, so every accepted format is pinned here and every rejected one is
required to REFUSE rather than guess.
"""
import math

import pytest

from covalentformer_eval.audit.values import Measurement, parse_measurement, to_nanomolar


class TestPlainNumbers:
    def test_integer(self):
        m = parse_measurement("33")
        assert m.value == 33.0 and not m.censored and m.ok

    def test_decimal(self):
        assert parse_measurement("11.4").value == pytest.approx(11.4)

    def test_thousands_separator(self):
        assert parse_measurement("10,000").value == pytest.approx(10000.0)

    def test_negative(self):
        assert parse_measurement("-1.2").value == pytest.approx(-1.2)

    def test_leading_plus(self):
        assert parse_measurement("+2.5").value == pytest.approx(2.5)


class TestDispersion:
    """`3.2 ± 1` is one measurement with a spread, not two numbers."""

    def test_plus_minus_unicode(self):
        m = parse_measurement("3.2 ± 1")
        assert m.value == pytest.approx(3.2)
        assert m.dispersion == pytest.approx(1.0)

    def test_plus_minus_ascii(self):
        m = parse_measurement("650 +/- 60")
        assert m.value == pytest.approx(650.0)
        assert m.dispersion == pytest.approx(60.0)

    def test_control_byte_pm_is_treated_as_pm(self):
        """Packets substitute U+0003 for the plus-or-minus sign."""
        m = parse_measurement("12.0 \u0003 0.4")
        assert m.value == pytest.approx(12.0)
        assert m.dispersion == pytest.approx(0.4)

    def test_parenthetical_ci_is_not_the_value(self):
        m = parse_measurement("100 (95% CI 80-120)")
        assert m.value == pytest.approx(100.0)


class TestCensored:
    def test_greater_than(self):
        m = parse_measurement(">50")
        assert m.value == pytest.approx(50.0)
        assert m.censored and m.censor == ">"

    def test_less_than(self):
        m = parse_measurement("<0.1")
        assert m.censored and m.censor == "<"

    def test_greater_equal(self):
        m = parse_measurement("≥10000")
        assert m.censored and m.censor == ">="

    def test_unicode_minus_in_censored(self):
        """U+2212 appears throughout these PDFs; it is a MINUS, not a hyphen."""
        m = parse_measurement("−5.3")
        assert m.value == pytest.approx(-5.3)


class TestIntervals:
    def test_hyphen_range_is_an_interval_not_a_subtraction(self):
        m = parse_measurement("2-6")
        assert m.interval == (2.0, 6.0)
        assert m.value == pytest.approx(4.0)  # midpoint, flagged as derived
        assert m.is_interval

    def test_en_dash_range(self):
        m = parse_measurement("13–16")
        assert m.interval == (13.0, 16.0)

    def test_unicode_minus_range(self):
        m = parse_measurement("7−22")
        assert m.interval == (7.0, 22.0)

    def test_negative_lower_bound_is_not_a_range(self):
        """`-5` must not parse as an open interval."""
        m = parse_measurement("-5")
        assert not m.is_interval
        assert m.value == pytest.approx(-5.0)


class TestScientific:
    def test_e_notation_with_decimal_mantissa(self):
        assert parse_measurement("1.2e3").value == pytest.approx(1200.0)

    def test_e_notation_with_signed_exponent(self):
        assert parse_measurement("5e-9").value == pytest.approx(5e-9)

    def test_bare_e_is_refused_as_ambiguous_with_the_ocr_range_defect(self):
        """`≤` OCRs to `e` in these PDFs, so `2e6` may be the range 2-6.

        Refusing is correct: picking either reading would invent a measurement.
        """
        m = parse_measurement("2e6")
        assert not m.ok
        assert m.reason == "ambiguous_e_notation_or_range"

    def test_times_ten_superscript(self):
        assert parse_measurement("1.2 × 10^3").value == pytest.approx(1200.0)

    def test_x_ten(self):
        assert parse_measurement("2 x 10-6").value == pytest.approx(2e-6)


class TestRefusals:
    """A refusal is a result. Guessing here would fabricate corrections."""

    @pytest.mark.parametrize(
        "raw", ["NT", "ND", "n.d.", "N.D.", "NA", "n/a", "-", "—", "", None,
                "not tested", "inactive", "weak", ">>100", "ca. several"],
    )
    def test_refuses(self, raw):
        m = parse_measurement(raw)
        assert not m.ok, f"should refuse {raw!r}"
        assert m.value is None

    def test_refusal_carries_a_reason(self):
        assert parse_measurement("NT").reason

    def test_percent_sign_is_kept_as_a_number(self):
        assert parse_measurement("45%").value == pytest.approx(45.0)


class TestUnits:
    def test_both_mu_codepoints_convert(self):
        """U+03BC and U+00B5 are different codepoints that both mean micro."""
        assert to_nanomolar(1.0, "μM") == pytest.approx(1000.0)
        assert to_nanomolar(1.0, "µM") == pytest.approx(1000.0)

    def test_molar_scale(self):
        assert to_nanomolar(1.0, "mM") == pytest.approx(1e6)
        assert to_nanomolar(1.0, "M") == pytest.approx(1e9)
        assert to_nanomolar(1.0, "nM") == pytest.approx(1.0)
        assert to_nanomolar(1.0, "pM") == pytest.approx(0.001)

    def test_unknown_unit_refuses(self):
        assert to_nanomolar(1.0, "mg/kg") is None
        assert to_nanomolar(1.0, None) is None


class TestSecondRoundArtefacts:
    """Regressions for artefacts that survived the first parser fix."""

    def test_space_separated_thousands(self):
        assert parse_measurement("37 000").value == pytest.approx(37000.0)
        assert parse_measurement("2 400 ± 990").value == pytest.approx(2400.0)

    def test_space_grouping_only_applies_to_three_digit_groups(self):
        """`37 0001` is not a thousands group; do not silently join it."""
        m = parse_measurement("37 0001")
        assert m.value != pytest.approx(370001.0)

    def test_truncated_micro_unit_is_refused(self):
        """`6 µ` lost its M; we cannot tell uM from ug/mL."""
        m = parse_measurement("6 µ")
        assert not m.ok and m.reason == "truncated_unit"

    def test_ocr_io_for_ten_is_refused(self):
        m = parse_measurement("3.0 X IO'7")
        assert not m.ok and m.reason == "corrupt_scientific_notation"

    def test_dose_qualifier_with_the_word_at(self):
        m = parse_measurement("53% at 500 nM")
        assert m.kind == "percent_at_concentration"

    def test_leading_dot_decimal(self):
        assert parse_measurement(".67").value == pytest.approx(0.67)


class TestSharedExponent:
    def test_exponent_after_dispersion_applies_to_the_value(self):
        """`1.2 ± 0.1 × 10⁻⁶` is 1.2e-6, not 1.2."""
        m = parse_measurement("1.2 ± 0.1 × 10⁻⁶")
        assert m.value == pytest.approx(1.2e-6)

    def test_shared_exponent_comparison_is_not_inverted(self):
        from covalentformer_eval.audit.silent_errors import Verdict, audit_direction
        a = audit_direction("1.2 ± 0.1 × 10⁻⁶",
                            "5.2 ± 0.4 × 10⁻⁷", "decrease")
        assert a.verdict is Verdict.AGREES
