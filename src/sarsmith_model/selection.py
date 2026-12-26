"""Checkpoint selection as an OFFLINE recomputation over recorded monitor values.

This is deliberately NOT a training behaviour. Every value it needs is already written to
`early_stopping.json` by every run that has ever completed, so any arm can be re-selected
without retraining, and adding it changes no existing experiment's behaviour.

WHY SMOOTH AT ALL, measured rather than assumed. The minimum's LOCATION is a property of DATA
ORDER: grouped puts it at step 52 in every arm measured, row-uniform at 26 in both seeds, and
M1's own runs moved 26 -> 52 across seeds at values within ~1.3%. Selecting the single lowest
evaluation of a noisy curve is the winner's curse, and the bias is optimistic precisely in the
value that then gets reported.

WHAT THIS MODULE REFUSES TO DO:

  - It never returns the smoothed choice INSTEAD of the argmin. Both travel together, with a
    `selections_agree` flag, because a disagreement between them is a result about selection
    stability and not a detail of the implementation.
  - It never pads the ends of the curve. A centred window is CLIPPED at the edges, averaging
    fewer points there; padding would invent evaluations that were never run. Clipping has its
    own hazard -- fewer points averaged can manufacture an artificial minimum at the last index
    -- which is recorded here because the first version of the test fell into it.
  - It never lets the UNTRAINED frozen reference into a window or into the choice. Eval index 0
    is the frozen backbone at a far higher value (M2: 1.7712 against a trained 1.3140); leaking
    it into the first trained point's window inflates that point and can move the selection,
    which would look like a finding.
  - It never reports a selection whose checkpoint does not exist, when asked not to: snapshots
    were saved only at improvements, so a smoothed winner may have no loadable checkpoint. The
    unrestricted answer is reported BESIDE the restricted one rather than replaced.

Ties go to the EARLIEST index, which is the conservative choice: it prefers the checkpoint that
needed less training to reach the same smoothed value.
"""
from dataclasses import dataclass, field as _field
from typing import Dict, List, Optional, Sequence

__all__ = ['EvalPoint', 'Selection', 'smooth_values', 'select_checkpoint',
           'select_from_early_stopping_report']


@dataclass(frozen=True)
class EvalPoint:
    """One recorded evaluation. `is_trained` False marks the frozen reference."""
    eval_index: int
    epoch: float
    value: float
    is_trained: bool = True
    ckpt: Optional[str] = None


def smooth_values(values: Sequence[float], window: int) -> List[float]:
    """Centred moving mean, CLIPPED at the edges -- never padded.

    An even window has no unique centre, so it is refused rather than silently rounded: a
    half-step shift would bias the selection toward one end of the curve.
    """
    if window % 2 == 0:
        raise ValueError('window must be odd so the mean is centred; got %d' % window)
    if window < 1:
        raise ValueError('window must be >= 1; got %d' % window)
    h = window // 2
    out = []
    for i in range(len(values)):
        lo, hi = max(0, i - h), min(len(values), i + h + 1)
        seg = values[lo:hi]
        out.append(sum(seg) / float(len(seg)))
    return out


@dataclass
class Selection:
    window: int
    n_trained: int
    n_excluded_untrained: int
    raw_argmin_index: int
    raw_value: float
    raw_ckpt: Optional[str]
    smoothed_argmin_index: int
    smoothed_value: float
    smoothed_ckpt: Optional[str]
    smoothed_choice_raw_value: float
    selections_agree: bool
    smoothed_by_index: Dict[int, float] = _field(default_factory=dict)
    restricted_to_existing_ckpt: bool = False
    smoothed_argmin_index_any_ckpt: Optional[int] = None
    window_fraction_of_curve: float = 0.0
    window_covers_most_of_curve: bool = False
    note: str = ''

    def as_dict(self) -> dict:
        return {
            'window': self.window,
            'n_trained': self.n_trained,
            'n_excluded_untrained': self.n_excluded_untrained,
            'raw_argmin_index': self.raw_argmin_index,
            'raw_value': self.raw_value,
            'raw_ckpt': self.raw_ckpt,
            'smoothed_argmin_index': self.smoothed_argmin_index,
            'smoothed_value': self.smoothed_value,
            'smoothed_ckpt': self.smoothed_ckpt,
            'smoothed_choice_raw_value': self.smoothed_choice_raw_value,
            'selections_agree': self.selections_agree,
            'smoothed_by_index': dict(self.smoothed_by_index),
            'restricted_to_existing_ckpt': self.restricted_to_existing_ckpt,
            'smoothed_argmin_index_any_ckpt': self.smoothed_argmin_index_any_ckpt,
            'window_fraction_of_curve': self.window_fraction_of_curve,
            'window_covers_most_of_curve': self.window_covers_most_of_curve,
            'note': self.note,
        }


def select_checkpoint(points: Sequence[EvalPoint], window: int = 3,
                      require_ckpt: bool = False) -> Selection:
    """Raw argmin AND smoothed argmin over the TRAINED evaluations, reported together."""
    trained = [p for p in points if p.is_trained]
    n_excl = len(points) - len(trained)
    if not trained:
        raise ValueError('no trained evaluations to select from (%d point(s), all untrained)'
                         % len(points))
    if window > len(trained):
        raise ValueError(
            'window %d exceeds the %d trained evaluation(s): every point would average the '
            'whole curve and the "smoothed minimum" would be an artefact of edge clipping '
            'rather than a selection' % (window, len(trained)))
    vals = [p.value for p in trained]
    sm = smooth_values(vals, window)

    def _argmin(seq, mask=None):
        best, bi = None, None
        for i, v in enumerate(seq):
            if mask is not None and not mask[i]:
                continue
            if best is None or v < best:          # strict <: ties go to the EARLIEST index
                best, bi = v, i
        return bi

    raw_i = _argmin(vals)
    sm_any = _argmin(sm)
    has_ck = [p.ckpt is not None for p in trained]
    sm_i = _argmin(sm, has_ck) if require_ckpt else sm_any
    if sm_i is None:
        raise ValueError('require_ckpt=True but no trained evaluation has a checkpoint')
    return Selection(
        window=window, n_trained=len(trained), n_excluded_untrained=n_excl,
        raw_argmin_index=trained[raw_i].eval_index, raw_value=vals[raw_i],
        raw_ckpt=trained[raw_i].ckpt,
        smoothed_argmin_index=trained[sm_i].eval_index, smoothed_value=sm[sm_i],
        smoothed_ckpt=trained[sm_i].ckpt, smoothed_choice_raw_value=vals[sm_i],
        selections_agree=(trained[raw_i].eval_index == trained[sm_i].eval_index),
        smoothed_by_index={trained[i].eval_index: sm[i] for i in range(len(trained))},
        restricted_to_existing_ckpt=bool(require_ckpt),
        smoothed_argmin_index_any_ckpt=trained[sm_any].eval_index,
        window_fraction_of_curve=round(window / float(len(trained)), 4),
        window_covers_most_of_curve=bool(window / float(len(trained)) > 0.5),
        note=('both choices are reported; a disagreement is a result about selection '
              'stability, not an implementation detail. THE SMOOTHED CHOICE IS '
              'WINDOW-DEPENDENT: on a V-shaped curve a wider window pulls the minimum toward '
              'the early descent, so the window must be stated with any selection it '
              'produces, and window_covers_most_of_curve flags a curve too short to smooth.'),
    )


def select_from_early_stopping_report(report: dict, window: int = 3,
                                      require_ckpt: bool = False) -> Selection:
    """Re-select from a run's own `early_stopping.json`, with no retraining.

    `is_trained` is read from the record rather than inferred from the value, so the frozen
    reference is identified by what the run RECORDED about it and not by a threshold.
    """
    pts = [EvalPoint(eval_index=h.get('eval_index', i), epoch=h.get('epoch', 0.0),
                     value=h['value'], is_trained=bool(h.get('is_trained', True)),
                     ckpt=h.get('ckpt'))
           for i, h in enumerate(report.get('history', []))]
    return select_checkpoint(pts, window=window, require_ckpt=require_ckpt)
