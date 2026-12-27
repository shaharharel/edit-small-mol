"""Smoothed checkpoint selection -- an OFFLINE recomputation over recorded monitor values.

The justification is measured, not assumed: the minimum's LOCATION is a property of DATA ORDER.
Grouped puts it at step 52 in every arm measured, row-uniform at 26 in both seeds, and M1's own
runs moved 26 -> 52 across seeds at values within ~1.3%. Selecting the single noisy minimum
inherits the winner's curse.

THE CENTRAL TEST IS NOT "DOES IT RUN". This project has already shipped a knob that appeared to
work while doing nothing, because `field_losses` divides by the weight sum and a uniform rescale
is a no-op. So smoothing must be shown to CHANGE THE SELECTION on a noisy curve and to be a
NO-OP on a monotone one; either property alone is satisfiable by a pass-through.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from sarsmith_model.selection import (  # noqa: E402
    EvalPoint, select_checkpoint, smooth_values,
)


def _pts(values, trained=None, ckpts=None):
    trained = [True] * len(values) if trained is None else trained
    return [EvalPoint(eval_index=i, epoch=0.5 * i, value=v, is_trained=t,
                      ckpt=(ckpts[i] if ckpts else 'ck_%03d' % i))
            for i, (v, t) in enumerate(zip(values, trained))]


# --------------------------------------------------------------------------------------
# the two halves that together exclude a pass-through
# --------------------------------------------------------------------------------------

def test_smoothing_CHANGES_the_selection_on_a_noisy_curve():
    """A dip that one noisy evaluation makes look best must not win under smoothing.

    Constructed so the raw argmin is a single downward spike surrounded by high neighbours,
    while a genuinely lower region sits elsewhere. This is the winner's curse in miniature.
    """
    # The curve is CONSTRUCTED so that smoothing moves the choice into a genuinely low
    # plateau rather than into an edge: a centred window that is CLIPPED at the ends averages
    # fewer points there, which can manufacture an artificial minimum at the last index. The
    # first draft of this test fell into exactly that and asserted the wrong index.
    #        0     1     2     3     4     5     6     7     8
    vals = [0.50, 0.50, 0.30, 0.52, 0.40, 0.40, 0.40, 0.40, 0.50]
    r = select_checkpoint(_pts(vals), window=3)
    assert r.raw_argmin_index == 2, r            # the single noisy spike
    assert r.smoothed_argmin_index == 5, r       # the plateau that is actually lower
    # the difference IS the result and must be visible, not hidden behind one answer
    assert r.selections_agree is False
    assert r.raw_value == pytest.approx(0.30)
    assert r.smoothed_choice_raw_value == pytest.approx(0.40)
    # the spike's NEIGHBOUR must not win either: a deep spike drags its neighbours' means down
    assert r.smoothed_by_index[3] > r.smoothed_by_index[5]


def test_smoothing_is_a_NO_OP_on_a_monotone_curve():
    """On a curve with no noise to remove, smoothing must not move the choice.

    Without this, a smoother that always picked (say) the middle of the curve would pass the
    test above while being useless.
    """
    vals = [0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30]
    r = select_checkpoint(_pts(vals), window=3)
    assert r.raw_argmin_index == 6
    assert r.smoothed_argmin_index == 6
    assert r.selections_agree is True


def test_window_1_is_EXACTLY_the_argmin_so_the_test_above_can_detect_a_passthrough():
    """window=1 must reproduce the raw argmin on the SAME curve that window=3 moves.

    This is the non-vacuity guard for the pair above: it proves the noisy-curve test is
    sensitive to the smoothing rather than to anything else in the function. If window=1 also
    returned index 5, the 'change' would not be attributable to smoothing at all.
    """
    vals = [0.50, 0.50, 0.30, 0.52, 0.40, 0.40, 0.40, 0.40, 0.50]
    r1 = select_checkpoint(_pts(vals), window=1)
    assert r1.raw_argmin_index == r1.smoothed_argmin_index == 2
    assert r1.selections_agree is True
    r3 = select_checkpoint(_pts(vals), window=3)
    assert r3.smoothed_argmin_index != r1.smoothed_argmin_index


# --------------------------------------------------------------------------------------
# the untrained reference must never contaminate a window or be selectable
# --------------------------------------------------------------------------------------

def test_the_FROZEN_untrained_point_is_never_selected_and_never_enters_a_WINDOW():
    """eval_index 0 is the frozen backbone (`is_trained: false`) at a much higher value.

    Letting 1.77 into the first trained point's smoothing window would inflate it and could
    move the selection -- a contamination that looks like a result.
    """
    vals = [1.7712, 1.3364, 1.3140, 1.4204, 1.3724]
    pts = _pts(vals, trained=[False, True, True, True, True])
    r = select_checkpoint(pts, window=3)
    assert r.raw_argmin_index == 2
    assert r.n_trained == 4 and r.n_excluded_untrained == 1
    # with the frozen value excluded, point 1's window is {1,2} -> mean of 1.3364,1.3140
    assert r.smoothed_by_index[1] == pytest.approx((1.3364 + 1.3140) / 2, abs=1e-9)
    # had the frozen value leaked in, this would be ~1.48 instead
    assert r.smoothed_by_index[1] < 1.4


def test_a_curve_with_no_trained_points_REFUSES_rather_than_returning_a_choice():
    pts = _pts([1.77], trained=[False])
    with pytest.raises(ValueError, match='no trained'):
        select_checkpoint(pts, window=3)


# --------------------------------------------------------------------------------------
# properties of the smoother itself
# --------------------------------------------------------------------------------------

def test_smooth_values_is_centred_and_clipped_at_the_EDGES_not_padded():
    """Padding with an invented value would fabricate data at the ends of the curve."""
    v = [1.0, 2.0, 3.0, 4.0]
    s = smooth_values(v, window=3)
    assert s[0] == pytest.approx((1.0 + 2.0) / 2)   # window clipped, NOT padded
    assert s[1] == pytest.approx((1.0 + 2.0 + 3.0) / 3)
    assert s[3] == pytest.approx((3.0 + 4.0) / 2)


def test_an_even_window_is_REFUSED_because_centring_would_be_ambiguous():
    with pytest.raises(ValueError, match='odd'):
        smooth_values([1.0, 2.0, 3.0], window=2)


def test_the_result_reports_BOTH_choices_and_their_checkpoints_side_by_side():
    """'Report the smoothed choice BESIDE the argmin, never instead of it.'"""
    vals = [0.50, 0.50, 0.30, 0.52, 0.40, 0.40, 0.40, 0.40, 0.50]
    r = select_checkpoint(_pts(vals), window=3)
    d = r.as_dict()
    for k in ('raw_argmin_index', 'raw_ckpt', 'raw_value',
              'smoothed_argmin_index', 'smoothed_ckpt', 'smoothed_value',
              'smoothed_choice_raw_value', 'selections_agree', 'window',
              'n_trained', 'n_excluded_untrained', 'smoothed_by_index'):
        assert k in d, k
    assert d['raw_ckpt'] != d['smoothed_ckpt']


def test_selection_is_restricted_to_checkpoints_that_EXIST_when_asked():
    """Snapshots were saved only at improvements, so a smoothed winner may have no checkpoint.

    Reporting a selection that cannot be loaded would be a recommendation nobody can act on, so
    `require_ckpt` restricts the choice to points that have one -- and the unrestricted answer
    is still reported beside it rather than replaced.
    """
    vals = [0.50, 0.50, 0.30, 0.52, 0.40, 0.40, 0.40, 0.40, 0.50]
    ck = ['ck0', 'ck1', 'ck2', 'ck3', 'ck4', None, 'ck6', 'ck7', 'ck8']
    r = select_checkpoint(_pts(vals, ckpts=ck), window=3, require_ckpt=True)
    assert r.smoothed_argmin_index == 6          # 5 is the best but has no checkpoint
    assert r.smoothed_argmin_index_any_ckpt == 5  # stated, not discarded
    assert r.restricted_to_existing_ckpt is True


# --------------------------------------------------------------------------------------
# the instrument must state when it does not apply
# --------------------------------------------------------------------------------------

def test_a_window_WIDER_than_the_curve_is_REFUSED_not_silently_clipped():
    """With window > n_trained every point averages the whole curve.

    The 'smoothed minimum' is then an artefact of edge clipping -- the end points average
    fewer values -- rather than a selection. Measured on the real runs: the production arms
    have only 3-4 trained evaluations, where a window of 5 or 7 is exactly this case.
    """
    pts = _pts([0.5, 0.4, 0.45])
    with pytest.raises(ValueError, match='exceeds'):
        select_checkpoint(pts, window=5)


def test_a_curve_too_SHORT_to_smooth_is_FLAGGED_even_when_it_is_accepted():
    """window 3 over 4 points is 75% of the curve: accepted, but it must say so.

    Without the flag a caller cannot tell a selection from a near-global mean, and this is
    the real condition of M2, M3-R and M3-M, which carry 4 trained evaluations each.
    """
    r = select_checkpoint(_pts([0.5, 0.33, 0.31, 0.42]), window=3)
    assert r.window_fraction_of_curve == pytest.approx(0.75)
    assert r.window_covers_most_of_curve is True
    long = select_checkpoint(_pts([0.5] * 13), window=3)
    assert long.window_covers_most_of_curve is False


def test_the_WINDOW_DEPENDENCE_is_real_and_the_note_says_so():
    """The same curve must be allowed to give different answers at different windows.

    This is not a defect to be hidden: on the real p4_grouped_s1 curve the smoothed choice
    marches 4 -> 3 -> 2 -> 1 as the window widens from 1 to 7. A caller quoting one window
    without saying which is selecting on a free parameter.
    """
    vals = [0.50, 0.50, 0.30, 0.52, 0.40, 0.40, 0.40, 0.40, 0.50]
    got = {w: select_checkpoint(_pts(vals), window=w).smoothed_argmin_index
           for w in (1, 3, 5, 7)}
    assert len(set(got.values())) > 1, got
    assert 'WINDOW-DEPENDENT' in select_checkpoint(_pts(vals), window=3).note
