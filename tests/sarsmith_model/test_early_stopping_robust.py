"""The two genuine gaps in early stopping: a cadence-invariant patience, and a CALIBRATED bar.

Four other items of the robust-early-stopping brief were found already implemented and are NOT
retested here: independent minimum tracking (`min_observed_ckpt` / `restore_target`), warmup,
per-field training losses, and optimizer/scheduler/sampler state across restore.

GAP 1 -- PATIENCE IN A UNIT THAT DOES NOT MOVE WITH THE CADENCE. `--eval-every` is currently
refused unless early stopping is off, and that refusal is CORRECT while patience counts
EVALUATIONS: a denser cadence then silently shortens training, so the knob would appear to
improve the curve while cutting the run. Counting EPOCHS decouples them, and the test below
proves the decoupling rather than checking that a flag is accepted.

GAP 2 -- A BAR DERIVED FROM MEASURED NOISE. The production bar is 0.5% against a median paired
paper-clustered SE of 1.299%. The calibration is built here; THE DEFAULT IS NOT CHANGED, because
raising the bar makes stopping MORE aggressive and the consequence has to be measured offline
first.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from sarsmith_model.early_stopping import (  # noqa: E402
    EarlyStopConfig, EarlyStopper, calibrate_min_rel_improvement,
)


def _run(stopper, values, eval_interval):
    """Feed a curve at a fixed cadence; return the epoch at which it stopped."""
    epoch = 0.0
    for v in values:
        epoch = round(epoch + eval_interval, 6)
        rec = stopper.observe(v, epoch, ckpt_dir='ck_%s' % epoch)
        if rec['should_stop']:
            return epoch
    return None


def _curve(eval_interval, until_epoch=6.0):
    """A curve defined as a function of EPOCH, sampled at the given cadence.

    The two cadences must see the SAME CURVE IN EPOCH TERMS or the comparison is confounded:
    feeding one value LIST at two cadences puts the improvement at two different epochs, which
    is a defect in the test rather than in the stopper. The first draft did exactly that.
    """
    vals, e = [], 0.0
    while e < until_epoch - 1e-9:
        e = round(e + eval_interval, 6)
        vals.append(1.0 if e < 1.0 - 1e-9 else 0.5)   # one improvement, at epoch 1.0
    return vals


# ======================================================================================
# GAP 1: the cadence must not change the training budget
# ======================================================================================

def test_EVALUATION_counted_patience_makes_a_DENSER_CADENCE_stop_sooner():
    """The defect, demonstrated before it is fixed -- this is why the flag is refused.

    Same patience budget, same curve shape in EPOCH terms, two cadences. With patience counted
    in evaluations the denser run stops at half the epoch of the sparser one: the cadence knob
    silently halved the training budget.
    """
    cfg = EarlyStopConfig(patience=2, min_epochs_before_stop=0.0, max_epochs=99.0)
    sparse = _run(EarlyStopper(cfg=cfg), _curve(0.5), eval_interval=0.5)
    dense = _run(EarlyStopper(cfg=cfg), _curve(0.25), eval_interval=0.25)
    assert sparse is not None and dense is not None
    # the denser cadence burns its two strikes in half the training
    assert dense <= sparse / 2 + 1e-9, (dense, sparse)


def test_EPOCH_counted_patience_stops_at_the_SAME_EPOCH_under_both_cadences():
    """The fix. Two cadences, one patience budget, comparable exposure.

    This is the test the brief asks for: it compares WHERE the runs stop, not whether the flag
    was accepted. Tolerance is one evaluation interval of the sparser run, because a stop can
    only be declared at an evaluation point.
    """
    cfg = EarlyStopConfig(patience_epochs=1.0, min_epochs_before_stop=0.0, max_epochs=99.0)
    sparse = _run(EarlyStopper(cfg=cfg), _curve(0.5), eval_interval=0.5)
    dense = _run(EarlyStopper(cfg=cfg), _curve(0.25), eval_interval=0.25)
    assert sparse is not None and dense is not None
    assert abs(dense - sparse) <= 0.5 + 1e-9, (dense, sparse)
    # and both stop one patience budget after the last improvement (epoch 1.0)
    assert sparse == pytest.approx(2.0, abs=1e-6)
    assert dense == pytest.approx(2.0, abs=1e-6)


def test_epoch_patience_still_stops_and_is_not_merely_disabled():
    """A 'fix' that never stops would pass the comparison above trivially."""
    cfg = EarlyStopConfig(patience_epochs=1.0, min_epochs_before_stop=0.0, max_epochs=99.0)
    s = EarlyStopper(cfg=cfg)
    assert _run(s, [1.0, 0.5] + [0.9] * 20, eval_interval=0.5) is not None  # noqa: E501
    assert s.stopped_reason and 'plateau' in s.stopped_reason


def test_the_two_patience_UNITS_are_mutually_exclusive_so_neither_silently_wins():
    with pytest.raises(ValueError, match='both'):
        EarlyStopConfig(patience=2, patience_epochs=1.0, patience_explicit=True).validate()


def test_evaluation_counted_patience_REMAINS_the_default_so_past_runs_are_unchanged():
    """The default must not move: every completed run's behaviour is a reference."""
    c = EarlyStopConfig()
    assert c.patience == 2
    assert c.patience_epochs is None
    assert c.min_rel_improvement == 0.005


# ======================================================================================
# GAP 2: the bar, derived -- but not applied by default
# ======================================================================================

def _pv(vals):
    return {'doc_%d' % i: v for i, v in enumerate(vals)}


def test_the_bar_is_DERIVED_from_paired_paper_values_and_shows_its_derivation():
    # the per-publication DIFFERENCES must vary, or the paired SE is exactly zero: a
    # constant shift is measured perfectly and yields a bar of 0.0, which is refused.
    a = _pv([1.00, 1.10, 0.90, 1.05, 0.95, 1.00, 1.02, 0.98])
    b = _pv([0.97, 1.12, 0.86, 1.07, 0.91, 1.01, 0.98, 0.99])
    out = calibrate_min_rel_improvement([a, b], n_boot=2000, seed=1)
    for k in ('threshold', 'median_paired_rel_se', 'n_pairs', 'multiple_of_se',
              'derivation', 'resample_unit', 'pairs'):
        assert k in out, k
    assert out['resample_unit'] == 'publication'
    assert out['threshold'] > 0
    assert out['threshold'] == pytest.approx(
        out['multiple_of_se'] * out['median_paired_rel_se'], rel=1e-9)


def test_a_NOISIER_panel_yields_a_HIGHER_bar_which_is_the_whole_point():
    """If the derived bar did not move with the noise it would be a literal in disguise."""
    base = [1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00]
    quiet = calibrate_min_rel_improvement(
        [_pv(base), _pv([0.990, 0.991, 0.989, 0.990, 0.991, 0.989, 0.990, 0.990])],
        n_boot=2000, seed=1)
    noisy = calibrate_min_rel_improvement(
        [_pv(base), _pv([0.99, 1.20, 0.80, 1.15, 0.85, 1.10, 0.90, 1.05])],
        n_boot=2000, seed=1)
    assert noisy['median_paired_rel_se'] > quiet['median_paired_rel_se'] * 5


def test_calibration_REFUSES_a_panel_too_small_to_estimate_noise_from():
    with pytest.raises(ValueError, match='at least'):
        calibrate_min_rel_improvement([_pv([1.0, 1.0]), _pv([0.9, 0.9])], n_boot=100, seed=1)


def test_calibration_requires_the_SAME_publications_on_both_sides_of_a_pair():
    """An unpaired comparison would inflate the SE and silently raise the bar."""
    a = {'doc_%d' % i: 1.0 for i in range(8)}
    b = {'doc_%d' % i: 0.9 for i in range(100, 108)}
    with pytest.raises(ValueError, match='common'):
        calibrate_min_rel_improvement([a, b], n_boot=100, seed=1)


def test_a_calibrated_config_RECORDS_where_its_bar_came_from():
    """A threshold with no provenance cannot be told from a picked one."""
    c = EarlyStopConfig()
    assert c.min_rel_improvement_source == 'literal_default'
    cal = {'threshold': 0.026, 'median_paired_rel_se': 0.013, 'multiple_of_se': 2.0,
           'n_pairs': 15, 'derivation': 'x', 'resample_unit': 'publication', 'pairs': []}
    c2 = EarlyStopConfig.from_calibration(cal)
    assert c2.min_rel_improvement == pytest.approx(0.026)
    assert c2.min_rel_improvement_source == 'calibrated'
    assert c2.calibration['median_paired_rel_se'] == pytest.approx(0.013)
    # the default is untouched by someone else's calibration
    assert EarlyStopConfig().min_rel_improvement == 0.005


def test_raising_the_bar_makes_stopping_MORE_aggressive_which_must_not_be_hidden():
    """The consequence the brief insists on: a higher bar stops sooner, not later.

    Same curve, two bars. The 2.6% bar rejects a 1% improvement that the 0.5% bar accepts, so
    patience runs out earlier. This is why the default does not move in the same commit.
    """
    curve = [1.0, 0.90, 0.891, 0.882, 0.873, 0.864, 0.855]   # ~1% steps after the first
    lo = EarlyStopper(cfg=EarlyStopConfig(min_rel_improvement=0.005, patience=2,
                                          min_epochs_before_stop=0.0, max_epochs=99.0))
    hi = EarlyStopper(cfg=EarlyStopConfig(min_rel_improvement=0.026, patience=2,
                                          min_epochs_before_stop=0.0, max_epochs=99.0))
    e_lo = _run(lo, curve, eval_interval=0.5)
    e_hi = _run(hi, curve, eval_interval=0.5)
    assert e_hi is not None
    assert e_lo is None or e_hi < e_lo, (e_hi, e_lo)
    # and the MINIMUM is still tracked under the aggressive bar -- the bound on the cost
    assert hi.min_observed_value == pytest.approx(min(curve[:len(curve)]), abs=0.05)


def test_a_ZERO_VARIANCE_calibration_is_REFUSED_because_a_zero_bar_accepts_anything():
    """A constant shift across every publication is measured perfectly: paired SE 0.

    That is a real measurement and a useless bar -- 0.0 accepts any improvement, so patience
    would never run out, which is the OPPOSITE failure to the 0.5% bar being corrected. It is
    refused rather than returned, because a zero threshold reads as a successful calibration.
    """
    a = _pv([1.00, 1.10, 0.90, 1.05, 0.95, 1.00, 1.02, 0.98])
    b = _pv([v - 0.01 for v in (1.00, 1.10, 0.90, 1.05, 0.95, 1.00, 1.02, 0.98)])
    with pytest.raises(ValueError, match='degenerate'):
        calibrate_min_rel_improvement([a, b], n_boot=500, seed=1)
