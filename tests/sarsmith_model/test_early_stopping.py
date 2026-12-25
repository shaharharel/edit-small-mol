"""Early stopping: the four required tests, and the traps that make each one necessary.

Every test here asserts a DECISION, not that the code ran. The spec's parameters are
restated in each test's docstring so a reader can check them against the order without
holding the config in their head.
"""

import json

import pytest

from sarsmith_model.early_stopping import (EarlyStopConfig, EarlyStopper, TrainingFault,
                                           nested_monitor_loss, write_early_stop_report)


def _row(paper, prompt, loss, plan=None):
    return {'paper_id': paper, 'prompt_id': prompt, 'loss': loss, 'plan_text': plan}


# --------------------------------------------------------------------------- objective

def test_the_nesting_is_load_bearing_and_a_flat_mean_gives_a_different_answer():
    """Products within prompt, prompts within paper, papers within arm.

    The order says the nesting is load-bearing and not the same as a flat mean. This
    builds the case that separates them: paper A contributes ONE prompt with a low loss,
    paper B contributes TEN prompts with a high loss. Flat-mean weights paper B ten to
    one; the nested mean weights the two papers equally, which is what "papers within
    arm" means.

    If someone ever replaces the objective with a flat mean, this test fails with a
    number rather than a style complaint.
    """
    rows = [_row('A', 'a1', 0.0)] + [_row('B', 'b%d' % i, 1.0) for i in range(10)]
    got = nested_monitor_loss(rows)

    assert got['value'] == pytest.approx(0.5), got          # (0.0 + 1.0) / 2 papers
    assert got['flat_mean_NOT_the_objective'] == pytest.approx(10 / 11.0)
    assert abs(got['nesting_changes_value_by']) > 0.25, (
        'the nested and flat means agree here, so this case no longer separates them')
    assert got['n_papers'] == 2 and got['n_prompts'] == 11


def test_identical_plans_are_deduped_per_prompt_before_any_averaging():
    """Planner collapse must not read as a confident low loss.

    A planner that emits the same plan ten times for one prompt has collapsed. Averaging
    first and deduping afterwards -- or not deduping -- would count that plan ten times
    and report a loss dominated by it.
    """
    rows = [_row('P', 'q1', 0.1, plan='SAME') for _ in range(10)] + [
        _row('P', 'q1', 0.9, plan='OTHER')]
    got = nested_monitor_loss(rows, dedupe_plans=True)

    assert got['n_duplicate_plans_dropped'] == 9, got
    assert got['n_products_after_dedupe'] == 2
    assert got['value'] == pytest.approx(0.5), got          # (0.1 + 0.9) / 2

    nodedupe = nested_monitor_loss(rows, dedupe_plans=False)
    assert nodedupe['value'] == pytest.approx((0.1 * 10 + 0.9) / 11)
    assert nodedupe['value'] < got['value'], (
        'collapse must not look BETTER than diversity under the monitor')


def test_rows_without_a_plan_are_never_deduped_together():
    """A missing plan is not a shared plan.

    Non-planner tasks carry no plan text. Treating `None == None` as a duplicate would
    collapse every product of a prompt into one, which silently rewrites the objective
    for three of the four arms.
    """
    rows = [_row('P', 'q1', 0.2), _row('P', 'q1', 0.8)]
    got = nested_monitor_loss(rows, dedupe_plans=True)
    assert got['n_duplicate_plans_dropped'] == 0
    assert got['n_products_after_dedupe'] == 2
    assert got['value'] == pytest.approx(0.5)


def test_an_empty_evaluation_refuses_to_return_a_number():
    """Zero rows is an empty measurement, not a converged one."""
    with pytest.raises(ValueError, match='empty measurement'):
        nested_monitor_loss([])


def test_a_nonfinite_loss_interrupts_rather_than_counting_as_a_checkpoint():
    """Immediate interrupt, per the order -- and NOT a strike against patience.

    Folding a NaN into the patience count is how two real faults become a "plateau" and
    the run reports convergence it never reached.
    """
    with pytest.raises(TrainingFault) as ei:
        nested_monitor_loss([_row('A', 'a', float('nan'))])
    assert ei.value.kind == 'nonfinite_loss'

    s = EarlyStopper()
    with pytest.raises(TrainingFault):
        s.observe(float('inf'), epoch=1.0)
    assert s.num_bad == 0, 'a fault must not be recorded as a non-improving checkpoint'


# ------------------------------------------------------------------------- the 4 gates

def test_plateau_stops_after_two_non_improving_checkpoints_but_not_before_the_floor():
    """REQUIRED: plateau. Stop after 2 consecutive checkpoints without >=0.5% relative
    improvement, counting from the first TRAINED checkpoint, earliest ordinary stop 1.5
    epochs.

    The floor is the part that is easy to drop: a run that plateaus at 0.5 and 1.0 epochs
    has met the patience condition, but the order forbids stopping before 1.5 epochs.
    """
    s = EarlyStopper(EarlyStopConfig())
    s.observe(5.0, epoch=0.0, ckpt_dir='ck0', is_trained=False)     # reference only
    r1 = s.observe(1.000, epoch=0.5, ckpt_dir='ck1')                # baseline
    assert r1['verdict'] == 'baseline_first_trained_checkpoint'
    assert s.num_bad == 0

    r2 = s.observe(0.999, epoch=1.0, ckpt_dir='ck2')   # 0.1% -- below the 0.5% bar
    assert r2['verdict'] == 'no_improvement' and s.num_bad == 1
    assert not r2['should_stop']

    r3 = s.observe(0.9985, epoch=1.0, ckpt_dir='ck3')
    assert s.num_bad == 2, 'patience is exhausted'
    assert not r3['should_stop'], (
        'patience met at 1.0 epochs but the 1.5-epoch floor forbids an ordinary stop')

    r4 = s.observe(0.998, epoch=1.5, ckpt_dir='ck4')
    assert r4['should_stop'] and 'plateau' in r4['stop_reason'], r4
    assert s.num_bad >= 2


def test_an_improvement_resets_patience_and_the_bar_is_relative_not_absolute():
    """REQUIRED: improvement reset. >=0.5% RELATIVE improvement clears the counter.

    Relative matters: an absolute bar of 0.005 would call a 0.004 drop from 0.10 a
    plateau and the same drop from 10.0 a plateau too, though the first is 4% and the
    second 0.04%.
    """
    s = EarlyStopper(EarlyStopConfig())
    s.observe(1.0, epoch=0.5, ckpt_dir='ck1')
    s.observe(0.999, epoch=1.0, ckpt_dir='ck2')
    assert s.num_bad == 1

    r = s.observe(0.990, epoch=1.5, ckpt_dir='ck3')    # 0.9% relative: clears the bar
    assert r['verdict'] == 'improved', r
    assert s.num_bad == 0, 'an improvement must reset the counter, not decrement it'
    assert s.best_ckpt == 'ck3'

    # Exactly at the bar counts as an improvement (>=, not >).
    s2 = EarlyStopper(EarlyStopConfig())
    s2.observe(1.0, epoch=0.5, ckpt_dir='a')
    r2 = s2.observe(0.995, epoch=1.0, ckpt_dir='b')
    assert r2['relative_improvement'] == pytest.approx(0.005)
    assert r2['verdict'] == 'improved', 'the bar is >=0.5%, not >0.5%'


def test_an_interrupted_run_resumes_with_identical_patience_and_best_state():
    """REQUIRED: interrupted resume.

    The differential that matters is not that the fields round-trip but that the NEXT
    DECISION is the same. A resumed stopper that lost `num_bad` would grant the run two
    fresh strikes and train past its stopping point, which looks like a longer run rather
    than like a bug.
    """
    a = EarlyStopper(EarlyStopConfig())
    for v, e, c in [(1.0, 0.5, 'ck1'), (0.999, 1.0, 'ck2')]:
        a.observe(v, epoch=e, ckpt_dir=c)

    b = EarlyStopper().load_state_dict(json.loads(json.dumps(a.state_dict())))
    assert (b.num_bad, b.best_value, b.best_ckpt, b.baseline_set) == (
        a.num_bad, a.best_value, a.best_ckpt, a.baseline_set)
    assert b.cfg.min_rel_improvement == a.cfg.min_rel_improvement

    ra = a.observe(0.9985, epoch=1.5, ckpt_dir='ck3')
    rb = b.observe(0.9985, epoch=1.5, ckpt_dir='ck3')
    assert ra['should_stop'] == rb['should_stop'] is True
    assert ra['stop_reason'] == rb['stop_reason']
    assert ra['num_bad'] == rb['num_bad']


def test_restore_picks_the_best_checkpoint_and_the_earliest_on_a_tie():
    """REQUIRED: restore. Best monitor value, earliest checkpoint on a tie.

    The tie rule is not cosmetic: two checkpoints with the same monitor value are not the
    same model, and picking the later one silently prefers more training on no evidence.
    The untrained step-0 evaluation is excluded even if it happens to hold the lowest
    value, because restoring it would discard the entire run.
    """
    s = EarlyStopper(EarlyStopConfig())
    s.observe(0.1, epoch=0.0, ckpt_dir='ck0', is_trained=False)     # lowest, untrained
    s.observe(0.50, epoch=0.5, ckpt_dir='ck1')
    s.observe(0.40, epoch=1.0, ckpt_dir='ck2')
    s.observe(0.40, epoch=1.5, ckpt_dir='ck3')                      # exact tie, later
    s.observe(0.60, epoch=2.0, ckpt_dir='ck4')

    assert s.restore_target() == 'ck2', 'earliest on tie, and never the untrained ck0'
    assert s.best_ckpt == 'ck2', 'a tie must not displace the earlier best'


def test_the_report_states_its_denominators_and_the_restore_target(tmp_path):
    """The artifact must carry what a reader needs to check the decision."""
    s = EarlyStopper(EarlyStopConfig())
    s.observe(1.0, epoch=0.5, ckpt_dir='ck1')
    s.observe(0.5, epoch=1.0, ckpt_dir='ck2')
    p = write_early_stop_report(str(tmp_path), s)
    doc = json.load(open(p))

    assert doc['restore_target'] == 'ck2'
    assert doc['n_trained_evals'] == 2
    assert doc['cfg']['patience'] == 2
    assert doc['cfg']['min_rel_improvement'] == 0.005
    assert doc['cfg']['min_epochs_before_stop'] == 1.5
    assert len(doc['history']) == 2
    assert doc['monitor_version']


def test_max_epochs_stops_even_while_still_improving():
    """Three epochs is a hard ceiling, not a suggestion."""
    s = EarlyStopper(EarlyStopConfig())
    r = None
    for i, e in enumerate([0.5, 1.0, 1.5, 2.0, 2.5, 3.0]):
        r = s.observe(1.0 - 0.1 * i, epoch=e, ckpt_dir='ck%d' % i)
    assert r['verdict'] == 'improved', 'still improving at the ceiling'
    assert r['should_stop'] and r['stop_reason'] == 'max_epochs_reached'


def test_step_zero_is_recorded_but_is_never_the_improvement_baseline():
    """Counting from step 0 would hand the run one free improvement.

    The first trained checkpoint always beats an untrained model by a wide margin. If
    that drop reset patience, every run would get an extra two checkpoints of slack
    before its real plateau could be detected.
    """
    s = EarlyStopper(EarlyStopConfig())
    r0 = s.observe(9.9, epoch=0.0, ckpt_dir='ck0', is_trained=False)
    assert r0['verdict'] == 'reference_only_untrained'
    assert s.baseline_set is False and s.best_value is None

    r1 = s.observe(1.0, epoch=0.5, ckpt_dir='ck1')
    assert r1['verdict'] == 'baseline_first_trained_checkpoint'
    assert r1['relative_improvement'] is None, (
        'no relative improvement is defined against an untrained reference')
    assert s.history[0]['value'] == 9.9, 'step 0 is still recorded as context'


def test_the_stopper_survives_a_real_checkpoint_round_trip_on_disk(tmp_path):
    """The resume gate at CHECKPOINT level, not just at object level.

    `test_an_interrupted_run_resumes_...` round-trips the stopper through JSON. That
    proves the state_dict is complete; it does NOT prove the training checkpoint actually
    carries it. A stopper whose state is correct but never written is indistinguishable
    from one that is written, until a run is interrupted -- and then the resumed run
    trains past its stopping point and looks merely longer.

    This writes the state through the same `extra` channel the trainer uses, reads it back
    from the file, and asserts the NEXT DECISION matches.
    """
    import json as _json

    s = EarlyStopper(EarlyStopConfig())
    s.observe(5.0, epoch=0.0, ckpt_dir='ck0', is_trained=False)
    s.observe(1.0, epoch=0.5, ckpt_dir='ck1')
    s.observe(0.999, epoch=1.0, ckpt_dir='ck2')
    assert s.num_bad == 1

    meta = tmp_path / 'meta.json'
    meta.write_text(_json.dumps({'extra': {'early_stop': s.state_dict()}}))

    loaded = _json.loads(meta.read_text())['extra']['early_stop']
    b = EarlyStopper().load_state_dict(loaded)

    ra = s.observe(0.9985, epoch=1.5, ckpt_dir='ck3')
    rb = b.observe(0.9985, epoch=1.5, ckpt_dir='ck3')
    assert (rb['should_stop'], rb['stop_reason'], rb['num_bad']) == (
        ra['should_stop'], ra['stop_reason'], ra['num_bad'])
    assert rb['should_stop'] is True
    assert b.restore_target() == s.restore_target()


def test_the_history_is_json_round_trippable_without_losing_a_decision():
    """Every value the report holds must survive JSON, including None.

    `relative_improvement` is None at the baseline and a float afterwards. A state_dict
    that cannot round-trip a None would either crash on save or coerce it to 0.0, and a
    0.0 relative improvement reads as a measured plateau rather than an undefined one.
    """
    import json as _json

    s = EarlyStopper(EarlyStopConfig())
    s.observe(9.9, epoch=0.0, ckpt_dir='ck0', is_trained=False)
    s.observe(1.0, epoch=0.5, ckpt_dir='ck1')
    s.observe(0.9, epoch=1.0, ckpt_dir='ck2')

    rt = _json.loads(_json.dumps(s.state_dict()))
    assert rt['history'][1]['relative_improvement'] is None, (
        'the baseline has no defined relative improvement; 0.0 would read as a plateau')
    assert rt['history'][2]['relative_improvement'] == pytest.approx(0.1)
    assert EarlyStopper().load_state_dict(rt).restore_target() == 'ck2'


def test_the_patience_anchor_and_the_restore_target_are_different_quantities():
    """"Best checkpoint" is ambiguous, and the two readings diverge on real traces.

    The stopping rule is defined against a >=0.5% relative bar, so the PATIENCE ANCHOR
    only moves on a decisive improvement. The checkpoint actually worth keeping is the one
    with the lowest monitor value, bar or no bar.

    Under a slow sub-threshold drift -- 1.0, 0.999, 0.9985 -- the anchor correctly stays at
    1.0 (nothing cleared the bar, so the run has plateaued and should stop) while the
    lowest observed is 0.9985. Restoring the anchor would discard two checkpoints that
    were genuinely better on the grounds that they were not better ENOUGH, which confuses
    a stopping criterion with a selection criterion.

    This test exists because the first version of the checkpoint round-trip test asserted
    the two were equal and failed. The expectation was wrong, not the code -- but the code
    had not said which it meant, so the ambiguity was mine either way.
    """
    s = EarlyStopper(EarlyStopConfig())
    s.observe(1.0, epoch=0.5, ckpt_dir='ck1')
    s.observe(0.999, epoch=1.0, ckpt_dir='ck2')
    s.observe(0.9985, epoch=1.5, ckpt_dir='ck3')

    assert s.best_ckpt == 'ck1', 'the anchor must not move on a sub-threshold drop'
    assert s.restore_target() == 'ck3', 'but the lowest observed value is what we keep'
    assert s.best_ckpt != s.restore_target(), (
        'this trace is the one that separates the two readings; if it stops separating '
        'them the test no longer covers the ambiguity it was written for')


def test_the_report_records_which_case_the_run_was(tmp_path):
    """A reader must not have to infer whether anchor and restore agreed."""
    import json as _json

    drift = EarlyStopper(EarlyStopConfig())
    for v, e, c in [(1.0, 0.5, 'ck1'), (0.999, 1.0, 'ck2'), (0.9985, 1.5, 'ck3')]:
        drift.observe(v, epoch=e, ckpt_dir=c)
    d = _json.load(open(write_early_stop_report(str(tmp_path), drift)))
    assert d['anchor_and_restore_agree'] is False
    assert d['restore_target'] == 'ck3' and d['patience_anchor_ckpt'] == 'ck1'

    decisive = EarlyStopper(EarlyStopConfig())
    for v, e, c in [(1.0, 0.5, 'a'), (0.5, 1.0, 'b')]:
        decisive.observe(v, epoch=e, ckpt_dir=c)
    sub = tmp_path / 'other'
    sub.mkdir()
    d2 = _json.load(open(write_early_stop_report(str(sub), decisive)))
    assert d2['anchor_and_restore_agree'] is True and d2['restore_target'] == 'b'
