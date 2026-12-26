"""Early stopping on a fixed monitor objective, with the nesting the order specifies.

Three things here are easy to get subtly wrong, and each is wrong in a direction that
looks like a working run:

1. **The objective is a NESTED mean, not a flat one.** Products within prompt, then
   prompts within paper, then papers within arm. A flat mean over examples silently
   weights papers by how many pairs they contributed, so a single heavily-sampled paper
   can carry the stopping decision for the whole arm. The two agree only when every
   group has the same size, which is exactly the case that never holds here.

2. **Patience counts from the first TRAINED checkpoint, not from step zero.** The step-0
   evaluation is recorded because it is the only untrained reference we get, but using it
   as the improvement baseline would hand the run one free "improvement" -- the large drop
   any run shows on its first checkpoint -- and reset patience on it.

3. **Planner collapse is deduped BEFORE averaging.** A planner that emits the same plan
   ten times for one prompt would otherwise have that plan counted ten times, and
   collapse would read as a confident low loss rather than as collapse.

Nonfinite loss, a corrupted checkpoint and invalid masking interrupt immediately rather
than being folded into the patience count: they are not evidence about convergence, and
treating them as a non-improving checkpoint would let two real faults look like a plateau
and stop the run with a "converged" verdict.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field as _field
from typing import Dict, List, Optional, Sequence, Tuple

MONITOR_VERSION = 'earlystop-v1'


class TrainingFault(RuntimeError):
    """A fault that must interrupt training rather than count as a checkpoint.

    Distinct from a non-improving checkpoint on purpose: a nonfinite loss is not a
    statement about convergence, and counting it as one lets two faults in a row stop the
    run and report "converged".
    """

    def __init__(self, kind: str, detail: str):
        super().__init__('%s: %s' % (kind, detail))
        self.kind = kind
        self.detail = detail


@dataclass
class EarlyStopConfig:
    """The order's parameters, named so a reader can check them against it."""

    min_rel_improvement: float = 0.005     # >= 0.5% relative, else "no improvement"
    patience: int = 2                      # consecutive non-improving EVALUATIONS
    # Patience in EPOCHS: a unit that does not move when the evaluation cadence does.
    # Counting evaluations means a denser cadence silently SHORTENS training, which is why
    # --eval-every is refused while patience is counted that way: the knob would appear to
    # improve the curve while cutting the run. When this is set it supersedes `patience`,
    # and --eval-every becomes safe because the budget no longer depends on the cadence.
    # DEFAULT None: evaluation-counted patience remains the default so that every completed
    # run's behaviour is unchanged and remains a usable reference.
    patience_epochs: Optional[float] = None
    patience_explicit: bool = False        # set True to assert both units were given on purpose
    # Provenance of the bar. 'literal_default' is the picked 0.5%; 'calibrated' means it was
    # DERIVED from measured paired noise. A threshold with no provenance cannot be told from a
    # picked one, which is how 0.5% survived against a median paired SE of 1.299%.
    min_rel_improvement_source: str = 'literal_default'
    calibration: Optional[dict] = None
    max_epochs: float = 3.0
    min_epochs_before_stop: float = 1.5    # earliest ORDINARY stop
    eval_points_per_epoch: int = 2         # half epoch and epoch end
    dedupe_plans: bool = True              # planner collapse guard

    def validate(self) -> 'EarlyStopConfig':
        """Refuse an ambiguous patience specification rather than letting one unit win."""
        if self.patience_epochs is not None and self.patience_explicit:
            raise ValueError(
                'both patience units were given (patience=%r evaluations AND '
                'patience_epochs=%r): they are different budgets and one would silently '
                'take precedence. Set exactly one.' % (self.patience, self.patience_epochs))
        if self.patience_epochs is not None and self.patience_epochs <= 0:
            raise ValueError('patience_epochs must be > 0; got %r' % self.patience_epochs)
        return self

    @classmethod
    def from_calibration(cls, cal: dict, **kw) -> 'EarlyStopConfig':
        """A config whose bar came from `calibrate_min_rel_improvement`, with its derivation.

        This does NOT change the class default: a calibration computed for one panel must not
        silently become the bar for every future run.
        """
        for k in ('threshold', 'median_paired_rel_se', 'multiple_of_se', 'n_pairs'):
            if k not in cal:
                raise ValueError('calibration is missing %r; refusing to set a bar whose '
                                 'derivation cannot be printed beside it' % k)
        return cls(min_rel_improvement=float(cal['threshold']),
                   min_rel_improvement_source='calibrated', calibration=dict(cal), **kw)

    def eval_epoch_fractions(self) -> List[float]:
        """Epoch fractions at which to evaluate, step 0 handled separately."""
        n = int(self.eval_points_per_epoch)
        out: List[float] = []
        e = 0
        while True:
            for k in range(1, n + 1):
                f = e + k / float(n)
                if f > self.max_epochs + 1e-9:
                    return out
                out.append(round(f, 6))
            e += 1


def nested_monitor_loss(rows: Sequence[dict], dedupe_plans: bool = True) -> dict:
    """Mean supervised loss averaged products -> prompts -> papers, within one arm.

    Each row needs ``paper_id``, ``prompt_id`` and ``loss``; ``plan_text`` is optional and
    only used for the planner-collapse dedupe. Returns the value together with the
    denominators at every level, because the value alone cannot tell a reader whether a
    level collapsed to one group.

    A flat mean is returned alongside, NOT as the objective but so the gap between them is
    visible: when they diverge the nesting is doing work, and when they agree the grouping
    is degenerate and the reader should know that too.
    """
    if not rows:
        raise ValueError('monitor loss over zero rows: that is an empty measurement, not '
                         'a converged one. Refusing to return a number.')

    by_paper: Dict[str, Dict[str, List[dict]]] = {}
    for r in rows:
        v = float(r['loss'])
        if not math.isfinite(v):
            raise TrainingFault('nonfinite_loss',
                                'row paper=%s prompt=%s loss=%r' %
                                (r.get('paper_id'), r.get('prompt_id'), r['loss']))
        by_paper.setdefault(str(r['paper_id']), {}).setdefault(str(r['prompt_id']), []).append(r)

    # PER-FIELD VALUES COME OUT OF THE SAME TRAVERSAL, not a second pass.
    # Computing them by calling this function again per field would (a) duplicate the
    # nesting and let the two drift, and (b) multiply the call count, which is how the
    # first attempt broke three tests that script the monitor per call. The dedupe
    # decision depends on plan_text and never on the loss, so one traversal gives every
    # field the identical grouping by construction.
    _fieldsets = {tuple(sorted(r.get('field_losses') or {})) for r in rows}
    _fields = sorted(rows[0].get('field_losses') or {}) if len(_fieldsets) == 1 else []

    n_dropped = 0
    paper_ids: List[str] = []
    paper_means: List[float] = []
    field_paper_means: Dict[str, List[float]] = {f: [] for f in _fields}
    n_prompts_total = 0
    n_products_total = 0
    for paper in sorted(by_paper):
        prompt_means: List[float] = []
        field_prompt_means: Dict[str, List[float]] = {f: [] for f in _fields}
        for prompt in sorted(by_paper[paper]):
            group = by_paper[paper][prompt]
            if dedupe_plans:
                seen: Dict[str, dict] = {}
                for r in group:
                    key = r.get('plan_text')
                    if key is None:
                        seen['\x00row%d' % len(seen)] = r     # no plan: never deduped
                    elif key not in seen:
                        seen[key] = r
                    else:
                        n_dropped += 1
                group = list(seen.values())
            n_products_total += len(group)
            prompt_means.append(sum(float(r['loss']) for r in group) / len(group))
            for f in _fields:
                field_prompt_means[f].append(
                    sum(float(r['field_losses'][f]) for r in group) / len(group))
        n_prompts_total += len(prompt_means)
        paper_ids.append(paper)
        paper_means.append(sum(prompt_means) / len(prompt_means))
        for f in _fields:
            field_paper_means[f].append(
                sum(field_prompt_means[f]) / len(field_prompt_means[f]))

    value = sum(paper_means) / len(paper_means)
    flat = sum(float(r['loss']) for r in rows) / len(rows)
    return {
        'value': value,
        'flat_mean_NOT_the_objective': flat,
        'nesting_changes_value_by': value - flat,
        'n_papers': len(paper_means),
        'n_prompts': n_prompts_total,
        'n_products_after_dedupe': n_products_total,
        'n_rows_in': len(rows),
        'n_duplicate_plans_dropped': n_dropped,
        'dedupe_plans': bool(dedupe_plans),
        'monitor_version': MONITOR_VERSION,
        # The same nested objective, per field, so that equal-field, content-only,
        # product-only and balanced selection criteria are an OFFLINE recomputation
        # over one set of measurements rather than one training run each. Empty when
        # the rows carry no per-field losses, or when their field sets differ -- in
        # which case a weighted sum of these would NOT equal the nested value under
        # those weights, and the flag says so rather than the number being quietly wrong.
        'field_values': {f: sum(v) / len(v) for f, v in field_paper_means.items()},
        # PER-PAPER means, so that paper-clustered intervals and leave-one-paper-out
        # sensitivity are exact arithmetic over the same aggregation rather than a
        # re-measurement. The arm value IS the mean of these, so dropping a paper is
        # the mean of the rest -- no approximation and no second pass over the model.
        'paper_values': dict(zip(paper_ids, paper_means)),
        'field_paper_values': {f: dict(zip(paper_ids, v))
                               for f, v in field_paper_means.items()},
        'field_sets_are_uniform': len(_fieldsets) == 1,
        'offline_reweighting_is_exact': bool(_fields) and len(_fieldsets) == 1,
    }


@dataclass
class EarlyStopper:
    """Patience over a fixed monitor objective. All state is serialisable."""

    cfg: EarlyStopConfig = _field(default_factory=EarlyStopConfig)
    best_value: Optional[float] = None
    best_eval_index: Optional[int] = None
    best_epoch: Optional[float] = None
    best_ckpt: Optional[str] = None
    num_bad: int = 0
    n_evals: int = 0
    baseline_set: bool = False
    history: List[dict] = _field(default_factory=list)
    stopped_reason: Optional[str] = None

    def observe(self, value: float, epoch: float, ckpt_dir: Optional[str] = None,
                is_trained: bool = True, detail: Optional[dict] = None) -> dict:
        """Record one evaluation and decide whether to continue.

        ``is_trained`` is False only for the step-zero evaluation, which is recorded as
        context and never becomes the improvement baseline.
        """
        if not math.isfinite(value):
            raise TrainingFault('nonfinite_loss', 'monitor value %r at epoch %s'
                                % (value, epoch))
        self.n_evals += 1
        rel = None
        improved = False

        if not is_trained:
            verdict = 'reference_only_untrained'
        elif not self.baseline_set:
            # First TRAINED checkpoint: the baseline. Patience counts from here, so this
            # one is neither an improvement nor a strike.
            self.baseline_set = True
            improved = True
            verdict = 'baseline_first_trained_checkpoint'
        else:
            rel = (self.best_value - value) / abs(self.best_value) if self.best_value else None
            improved = rel is not None and rel >= self.cfg.min_rel_improvement
            verdict = 'improved' if improved else 'no_improvement'

        if improved or (is_trained and self.best_value is None):
            self.best_value = value
            self.best_eval_index = self.n_evals - 1
            self.best_epoch = epoch
            self.best_ckpt = ckpt_dir
            self.num_bad = 0
        elif is_trained:
            # Strictly-better-only: an exact tie does NOT displace the earlier checkpoint,
            # which is the "earliest on tie" rule applied at record time rather than at
            # restore time, where a later equal value would already have overwritten it.
            self.num_bad += 1

        rec = {
            'eval_index': self.n_evals - 1,
            'epoch': epoch,
            'value': value,
            'relative_improvement': rel,
            'verdict': verdict,
            'num_bad': self.num_bad,
            'best_value': self.best_value,
            'best_eval_index': self.best_eval_index,
            'ckpt': ckpt_dir,
            'is_trained': bool(is_trained),
        }
        if detail:
            rec['detail'] = detail
        self.history.append(rec)

        rec['should_stop'], rec['stop_reason'] = self._stop_decision(epoch)
        if rec['should_stop']:
            self.stopped_reason = rec['stop_reason']
        return rec

    def _stop_decision(self, epoch: float) -> Tuple[bool, Optional[str]]:
        if epoch >= self.cfg.max_epochs - 1e-9:
            return True, 'max_epochs_reached'
        if self.cfg.patience_epochs is not None:
            # Cadence-invariant: stop once this much TRAINING has passed since the last
            # improvement, however many evaluations happened in between.
            if self.best_epoch is None:
                return False, None
            since = epoch - float(self.best_epoch)
            if since + 1e-9 >= self.cfg.patience_epochs:
                if epoch + 1e-9 < self.cfg.min_epochs_before_stop:
                    return False, None
                return True, ('plateau_%.3f_epochs_without_%.1f%%_improvement'
                              % (self.cfg.patience_epochs,
                                 100 * self.cfg.min_rel_improvement))
            return False, None
        if self.num_bad >= self.cfg.patience:
            if epoch + 1e-9 < self.cfg.min_epochs_before_stop:
                # Patience is exhausted but the floor is not reached. Do NOT reset the
                # counter: an early plateau that persists should stop at the floor, not
                # have to re-earn two more strikes after it.
                return False, None
            return True, 'plateau_%d_checkpoints_without_%.1f%%_improvement' % (
                self.cfg.patience, 100 * self.cfg.min_rel_improvement)
        return False, None

    def state_dict(self) -> dict:
        return {
            'best_value': self.best_value, 'best_eval_index': self.best_eval_index,
            'best_epoch': self.best_epoch, 'best_ckpt': self.best_ckpt,
            'num_bad': self.num_bad, 'n_evals': self.n_evals,
            'baseline_set': self.baseline_set, 'history': list(self.history),
            'stopped_reason': self.stopped_reason,
            'cfg': {
                'min_rel_improvement': self.cfg.min_rel_improvement,
                'patience': self.cfg.patience, 'max_epochs': self.cfg.max_epochs,
                'min_epochs_before_stop': self.cfg.min_epochs_before_stop,
                'eval_points_per_epoch': self.cfg.eval_points_per_epoch,
                'dedupe_plans': self.cfg.dedupe_plans,
            },
            'monitor_version': MONITOR_VERSION,
        }

    def load_state_dict(self, d: dict) -> 'EarlyStopper':
        c = d.get('cfg') or {}
        self.cfg = EarlyStopConfig(**{k: c[k] for k in c if k in
                                      EarlyStopConfig.__dataclass_fields__})
        for k in ('best_value', 'best_eval_index', 'best_epoch', 'best_ckpt', 'num_bad',
                  'n_evals', 'baseline_set', 'stopped_reason'):
            setattr(self, k, d.get(k))
        self.num_bad = int(self.num_bad or 0)
        self.n_evals = int(self.n_evals or 0)
        self.baseline_set = bool(self.baseline_set)
        self.history = list(d.get('history') or [])
        return self

    @property
    def min_observed_value(self) -> Optional[float]:
        """The LOWEST value ever observed on a trained checkpoint.

        Exposed beside `best_value` (the patience ANCHOR, which moves only on a
        >=min_rel_improvement gain) because they are DIFFERENT QUANTITIES and conflating them
        is how a minimum gets discarded. Measured divergence in production: the structure-only
        arm's anchor is step 39 at 1.342606 while its minimum is step 52 at 1.336066, a 0.487%
        gain that fell just under the 0.5% bar.
        """
        vals = [h['value'] for h in self.history if h.get('is_trained')]
        return min(vals) if vals else None

    def restore_target(self) -> Optional[str]:
        """The checkpoint to restore: LOWEST monitor value, earliest on tie.

        **"Best" is two different quantities here and they diverge.** `best_value` /
        `best_ckpt` are the PATIENCE ANCHOR: they move only on a >=0.5% relative
        improvement, because that is what the stopping rule is defined against.
        `restore_target` is the lowest value ever observed, whether or not the drop
        cleared the bar.

        They coincide whenever improvements are decisive, and separate under a slow
        sub-threshold drift: values 1.0, 0.999, 0.9985 leave the anchor at 1.0 -- correctly,
        nothing cleared the bar -- while the lowest observed is 0.9985. Restoring the
        anchor there would discard two checkpoints that really were better, on the grounds
        that they were not better ENOUGH, which confuses a stopping criterion with a
        selection criterion.

        Re-derived from history rather than trusting a stored field, so a tie that arrived
        after a reload is resolved the same way as one within a single process.
        """
        trained = [h for h in self.history if h.get('is_trained') and h.get('ckpt')]
        if not trained:
            return None
        lo = min(h['value'] for h in trained)
        for h in trained:                       # history is in order: first wins the tie
            if h['value'] <= lo + 1e-12:
                return h['ckpt']
        return None


def write_early_stop_report(run_dir: str, stopper: EarlyStopper) -> str:
    path = os.path.join(run_dir, 'early_stopping.json')
    doc = stopper.state_dict()
    doc['restore_target'] = stopper.restore_target()
    doc['patience_anchor_ckpt'] = stopper.best_ckpt
    doc['patience_anchor_value'] = stopper.best_value
    # THE TRUE MINIMUM, under a name that cannot be misread.
    # `best_value` is the patience ANCHOR, which moves only on a >=0.5% relative
    # improvement -- so on a run that drifts down slowly it reports a HIGHER number than
    # the run actually reached. Observed in the tiny end-to-end: best_value 11.926588
    # while the run reached 11.924938 and restore_target correctly pointed at the lower
    # one. Anyone quoting `best_value` as the arm's best monitor loss would understate
    # it, and the field name invites exactly that.
    _trained = [h for h in stopper.history if not h.get('is_diagnostic')]
    if _trained:
        _lo = min(_trained, key=lambda h: h['value'])
        doc['min_observed_value'] = _lo['value']
        doc['min_observed_epoch'] = _lo.get('epoch')
        doc['min_observed_ckpt'] = stopper.restore_target()
        doc['best_value_is_the_anchor_not_the_minimum'] = (
            stopper.best_value is not None and _lo['value'] < stopper.best_value)
    doc['anchor_and_restore_agree'] = (stopper.best_ckpt == stopper.restore_target())
    doc['note_on_best'] = (
        'restore_target is the LOWEST observed monitor value (earliest on tie). '
        'patience_anchor_* moves only on a >=0.5% relative improvement. They diverge '
        'under sub-threshold drift; that is intended, and anchor_and_restore_agree '
        'records which case this run was.')
    doc['n_trained_evals'] = sum(1 for h in stopper.history if h.get('is_trained'))
    with open(path, 'w') as fh:
        json.dump(doc, fh, indent=2, sort_keys=True)
    return path


def calibrate_min_rel_improvement(paper_values: Sequence[dict], *, n_boot: int = 20000,
                                  seed: int = 20261227, multiple_of_se: float = 2.0,
                                  min_publications: int = 5) -> dict:
    """Derive the minimum-improvement bar from MEASURED noise instead of picking it.

    `paper_values` is one {publication_id: value} mapping per checkpoint, in training order --
    exactly the `paper_values` already written by the monitor re-score, so this is arithmetic
    over numbers on disk rather than a new measurement.

    WHICH NOISE. Early stopping tests whether checkpoint N improved on the best so far: a
    PAIRED difference over the SAME publications. So the bar must clear the uncertainty of THAT
    quantity, not the marginal spread of either checkpoint's value, and never max-to-min
    trajectory wobble, which mixes the systematic post-minimum rise with measurement noise and
    is not an uncertainty estimate at all.

    THE RESAMPLE UNIT IS THE PUBLICATION. Monitor rows within a publication are not independent;
    resampling rows would understate the SE and hand back a bar that is too low -- the exact
    failure being corrected.

    MEASURED on the four production arms (15 consecutive trained pairs): median paired SE is
    1.299% of the monitor value, against a production bar of 0.500% -- below one SE.

    RAISING THE BAR MAKES STOPPING MORE AGGRESSIVE, so this returns a PROPOSAL with its
    derivation attached and changes no default. The consequence has to be recomputed offline
    over completed runs before it is adopted.
    """
    import random as _random
    import statistics as _st

    if len(paper_values) < 2:
        raise ValueError('need at least 2 checkpoints to form a paired difference; got %d'
                         % len(paper_values))
    rng = _random.Random(seed)
    pairs = []
    for i in range(1, len(paper_values)):
        a, b = paper_values[i - 1], paper_values[i]
        common = sorted(set(a) & set(b))
        if not common:
            raise ValueError('checkpoints %d and %d share no common publications; an '
                             'UNPAIRED comparison inflates the SE and silently raises the bar'
                             % (i - 1, i))
        if len(common) < min_publications:
            raise ValueError('only %d common publication(s) between checkpoints %d and %d; '
                             'need at least %d to estimate noise rather than invent it'
                             % (len(common), i - 1, i, min_publications))
        diffs = [b[k] - a[k] for k in common]
        base = sum(a[k] for k in common) / float(len(common))
        n = len(diffs)
        means = []
        for _ in range(n_boot):
            means.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
        se = _st.pstdev(means)
        rel = (se / abs(base)) if base else float('inf')
        pairs.append({'from_index': i - 1, 'to_index': i, 'n_publications': n,
                      'mean_paired_diff': sum(diffs) / n, 'paired_se': se,
                      'base_value': base, 'paired_rel_se': rel})
    med = _st.median([p['paired_rel_se'] for p in pairs])
    if med <= 0.0:
        # Every publication moved by the SAME amount, so the paired difference has no
        # variance. That is a real measurement, not an error -- but a bar of 0.0 accepts ANY
        # improvement, including numerical noise, so patience would never run out. Refusing is
        # the opposite failure to the one being corrected and must not be returned silently.
        raise ValueError(
            'calibration is degenerate: the median paired relative SE is %r, so the derived '
            'bar would be 0.0 and would accept any improvement at all. This happens when every '
            'publication moves by an identical amount; supply checkpoints whose per-publication '
            'differences actually vary.' % med)
    return {
        'threshold': multiple_of_se * med,
        'median_paired_rel_se': med,
        'multiple_of_se': multiple_of_se,
        'n_pairs': len(pairs),
        'n_boot': n_boot,
        'seed': seed,
        'resample_unit': 'publication',
        'pairs': pairs,
        'derivation': ('threshold = %.3f x median paired paper-clustered relative SE (%.5f) '
                       '= %.5f. The paired difference over the SAME publications is the '
                       'quantity early stopping tests. RAISING THE BAR STOPS RUNS SOONER, so '
                       'this is a proposal: recompute each completed run offline before '
                       'adopting it.' % (multiple_of_se, med, multiple_of_se * med)),
    }
