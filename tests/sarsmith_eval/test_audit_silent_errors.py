"""Tests for the silent-error recomputation.

Two properties matter more than coverage here:
  * a real contradiction is CAUGHT (otherwise the audit is theatre), and
  * an ambiguous case is REFUSED (otherwise the audit manufactures corrections
    against correct human readings).
The refusal tests are therefore as load-bearing as the detection tests.
"""
import pytest

from covalentformer_eval.audit.polarity import Polarity, endpoint_polarity
from covalentformer_eval.audit.silent_errors import (
    Verdict,
    audit_direction,
    audit_objective_met,
)


class TestDirectionDetection:
    def test_catches_the_real_inversion_found_by_hand(self):
        """doc_44142: 0.9 -> 73.9 uM, an 82-fold LOSS, recorded as a decrease."""
        a = audit_direction("0.9", "73.9", "decrease", units="μM")
        assert a.verdict is Verdict.CONTRADICTS
        assert a.derived == "increase"

    def test_agrees_on_a_correct_decrease(self):
        a = audit_direction("11.4", "2.30", "decrease")
        assert a.verdict is Verdict.AGREES

    def test_agrees_on_a_correct_increase(self):
        assert audit_direction("33", "37", "increase").verdict is Verdict.AGREES

    def test_dispersion_does_not_confuse_the_comparison(self):
        a = audit_direction("3.2 ± 1", "650 ± 60", "increase")
        assert a.verdict is Verdict.AGREES

    def test_catches_inversion_behind_dispersion(self):
        a = audit_direction("650 ± 60", "3.2 ± 1", "increase")
        assert a.verdict is Verdict.CONTRADICTS


class TestDirectionRefusals:
    def test_refuses_when_a_value_is_not_a_number(self):
        a = audit_direction("5", "NT", "increase")
        assert a.verdict is Verdict.INDETERMINATE

    def test_refuses_overlapping_censored_bounds(self):
        """`>50` vs `>100` could both be 1000. No direction is established."""
        a = audit_direction(">50", ">100", "increase")
        assert a.verdict is Verdict.INDETERMINATE
        assert a.reason == "censored_bounds_overlap"

    def test_decides_censored_bounds_that_cannot_overlap(self):
        """5 -> >50 is an increase whatever the true value is."""
        a = audit_direction("5", ">50", "increase")
        assert a.verdict is Verdict.AGREES

    def test_catches_contradiction_across_a_censored_bound(self):
        a = audit_direction("5", ">50", "decrease")
        assert a.verdict is Verdict.CONTRADICTS

    def test_refuses_overlapping_intervals(self):
        a = audit_direction("2-6", "4-8", "increase")
        assert a.verdict is Verdict.INDETERMINATE
        assert a.reason == "interval_overlap"

    def test_never_overturns_an_unchanged_judgement(self):
        """11.4 -> 11.5 called unchanged is a tolerance call, not an error."""
        a = audit_direction("11.4", "11.5", "unchanged")
        assert a.verdict is Verdict.INDETERMINATE


class TestPolaritySeparatesFromDirection:
    def test_ic50_lower_is_better(self):
        assert endpoint_polarity("ACKR3 IC50") is Polarity.LOWER_BETTER

    def test_pic50_higher_is_better(self):
        assert endpoint_polarity("pIC50") is Polarity.HIGHER_BETTER

    def test_selectivity_ratio_built_on_ic50_is_higher_better(self):
        assert endpoint_polarity("IC50 selectivity ratio") is Polarity.HIGHER_BETTER

    def test_logp_is_context_dependent_not_guessed(self):
        assert endpoint_polarity("cLogP") is Polarity.CONTEXT_DEPENDENT

    def test_unknown_endpoint_is_unknown(self):
        assert endpoint_polarity("Tanimoto similarity to hit") is Polarity.UNKNOWN

    def test_same_improvement_opposite_numerical_directions(self):
        """The axis-conflation this audit exists to catch."""
        ic50 = audit_direction("100", "10", "decrease")
        pic50 = audit_direction("7", "8", "increase")
        assert ic50.verdict is Verdict.AGREES and pic50.verdict is Verdict.AGREES
        assert endpoint_polarity("IC50") is Polarity.LOWER_BETTER
        assert endpoint_polarity("pIC50") is Polarity.HIGHER_BETTER


def _dir(before, after, recorded):
    return audit_direction(before, after, recorded)


class TestObjectiveMet:
    def test_catches_a_verdict_that_contradicts_its_arithmetic(self):
        d = _dir("10", "100", "increase")
        o = audit_objective_met(
            True,
            objective_text="improve potency against FGFR4",
            endpoint="FGFR4 IC50",
            desired_direction="decrease",
            direction=d,
        )
        assert o.verdict is Verdict.CONTRADICTS
        assert o.derived is False

    def test_agrees_with_a_correct_verdict(self):
        d = _dir("100", "10", "decrease")
        o = audit_objective_met(
            True,
            objective_text="improve potency against FGFR4",
            endpoint="FGFR4 IC50",
            desired_direction="decrease",
            direction=d,
        )
        assert o.verdict is Verdict.AGREES

    def test_uses_polarity_when_desired_direction_is_absent(self):
        d = _dir("100", "10", "decrease")
        o = audit_objective_met(
            True,
            objective_text="improve potency",
            endpoint="IC50",
            desired_direction=None,
            direction=d,
        )
        assert o.verdict is Verdict.AGREES


class TestObjectiveMetRefusals:
    """Each of these would be a fabricated correction if we decided it."""

    def test_refuses_a_threshold_objective(self):
        d = _dir("100", "50", "decrease")
        o = audit_objective_met(
            True,
            objective_text="achieve IC50 below 10 nM",
            endpoint="IC50",
            desired_direction="decrease",
            direction=d,
        )
        assert o.verdict is Verdict.INDETERMINATE
        assert "threshold" in o.reason

    def test_refuses_a_maintenance_objective(self):
        d = _dir("10", "12", "increase")
        o = audit_objective_met(
            True,
            objective_text="improve solubility while maintaining potency",
            endpoint="IC50",
            desired_direction="decrease",
            direction=d,
        )
        assert o.verdict is Verdict.INDETERMINATE

    def test_refuses_multiple_objectives(self):
        d = _dir("100", "10", "decrease")
        o = audit_objective_met(
            True,
            objective_text="improve potency",
            endpoint="IC50",
            desired_direction="decrease",
            direction=d,
            n_objective_endpoints=3,
        )
        assert o.verdict is Verdict.INDETERMINATE

    def test_refuses_when_polarity_unknown_and_no_desired_direction(self):
        d = _dir("1", "2", "increase")
        o = audit_objective_met(
            True,
            objective_text="probe the binding mode",
            endpoint="Tanimoto similarity",
            desired_direction=None,
            direction=d,
        )
        assert o.verdict is Verdict.INDETERMINATE

    def test_refuses_when_direction_is_undecidable(self):
        d = _dir(">50", ">100", "increase")
        o = audit_objective_met(
            True,
            objective_text="improve potency",
            endpoint="IC50",
            desired_direction="decrease",
            direction=d,
        )
        assert o.verdict is Verdict.INDETERMINATE

    def test_refuses_context_dependent_endpoint(self):
        d = _dir("3.1", "4.2", "increase")
        o = audit_objective_met(
            False,
            objective_text="modulate lipophilicity",
            endpoint="cLogP",
            desired_direction=None,
            direction=d,
        )
        assert o.verdict is Verdict.INDETERMINATE


class TestArtefactsFoundInTheFirstCorpusRun:
    """Each of these produced a FALSE contradiction in the first full run.

    They are regression tests on the audit itself: a false correction against a
    correct human reading is worse than no audit, so each artefact class is
    pinned to the behaviour that refuses or harmonises rather than reports.
    """

    def test_inline_units_are_harmonised_not_compared_bare(self):
        """`15 nM -> 2.2 uM` really is an INCREASE (15 -> 2200 nM)."""
        a = audit_direction("15 ± 4 nM", "2.2 ± 1.0 µM", "increase")
        assert a.verdict is Verdict.AGREES
        assert a.unit_harmonised_to == "nM"

    def test_inline_unit_harmonisation_still_catches_a_real_inversion(self):
        a = audit_direction("15 nM", "2.2 µM", "decrease")
        assert a.verdict is Verdict.CONTRADICTS

    def test_non_convertible_inline_unit_mismatch_is_refused(self):
        """ug/mL against mg/mL is a real mismatch we do not convert here."""
        a = audit_direction("160 μg/mL", "0.59 mg/mL", "increase")
        assert a.verdict is Verdict.INDETERMINATE
        assert a.reason.startswith("inline_unit_mismatch")

    def test_percent_at_concentration_against_an_ic50_is_refused(self):
        """`37% @ 10 uM` and `5350 nM` are different kinds of measurement."""
        a = audit_direction("5350", "37% @ 10 µM", "decrease")
        assert a.verdict is Verdict.INDETERMINATE
        assert a.reason.startswith("mixed_measurement_kind")

    def test_bare_percent_against_an_absolute_is_refused(self):
        a = audit_direction("45%", "11", "increase")
        assert a.verdict is Verdict.INDETERMINATE
        assert a.reason.startswith("mixed_measurement_kind")

    def test_superscript_scientific_notation_parses(self):
        """`1.0 x 10^-7 -> 5.8 x 10^-9` is a DECREASE; NFKC yields U+2212."""
        a = audit_direction("1.0 × 10⁻⁷", "5.8 × 10⁻⁹",
                            "decrease")
        assert a.verdict is Verdict.AGREES

    def test_corrupt_exponent_is_refused_not_read_as_its_mantissa(self):
        """OCR turns 10^5 into `10s`; returning 60.6 would be a fabrication."""
        a = audit_direction("60.6 x 10s ± 0.4", "5.59 x 103 ± 0.5", "decrease")
        assert a.verdict is Verdict.INDETERMINATE

    def test_parenthetical_n_is_not_the_value(self):
        """`0.11 (n = 3) -> 9 (n = 4)` is a genuine inversion, not a parse bug."""
        a = audit_direction("0.11 (n = 3)", "9 (n = 4)", "decrease")
        assert a.verdict is Verdict.CONTRADICTS
        assert a.derived == "increase"
