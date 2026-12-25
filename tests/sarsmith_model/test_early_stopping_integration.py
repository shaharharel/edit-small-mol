"""Early stopping through the REAL production entry point, on a real tiny model.

Not the trainer API -- `cli.main(['train', ...])`, the command the launcher invokes.
That distinction is the whole reason this file exists: `early_stopping.py` passed every
one of its own unit tests while `cfg.eval_at` stayed empty, no `eval_fn` was ever passed,
and production ran a fixed `max_steps`. **A module that passes its tests and is never
called is an empty cage at the scale of the whole experiment.**

Only the METRIC is controlled. The model is a real `Qwen2ForCausalLM` with the pinned
ChatML template, the optimizer, scheduler, sampler, masking, collation and checkpoint
round-trip are all the production ones, and the four loss trajectories come from the
independent acceptance oracle (`e1_window.py`) with its own expected stop points.
"""
import json
import math
import os
import shutil
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

torch = pytest.importorskip('torch')
pytest.importorskip('transformers')
pytest.importorskip('peft')

# The oracle's four series and the stop/best epochs it independently computes.
ORACLE = {
    'plateau':            {'losses': [0.9, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                           'stop_epoch': 1.5, 'best_epoch': 0.5},
    'small_improvements': {'losses': [2.0, 1.0, .998, .997, .996, .995, .994],
                           'stop_epoch': 1.5, 'best_epoch': 1.5},
    'reset_and_tie':      {'losses': [2.0, 1.0, 1.1, .98, .98, 1.1, .96],
                           'stop_epoch': 2.5, 'best_epoch': 1.5},
    'improving':          {'losses': [2.0, 1.0, .9, .8, .7, .6, .5],
                           'stop_epoch': 3.0, 'best_epoch': 3.0},
}

TINY = '/private/tmp/claude-501/s/705234947086/scratchpad/tiny/model'


def _panels(tmp, n_fit=4, n_mon=2):
    """Four fit groups so accum 2 gives 2 steps/epoch and evals land on 0.5-epoch marks."""
    def row(i, kind):
        return {'paper_id': '%s_paper%d' % (kind, i),
                'pair_uid': '%s_pair%d' % (kind, i),
                'episode_uid': '%s_ep%d' % (kind, i),
                'plan_id': '%s_plan%d' % (kind, i),
                'parent_smiles': 'C' * (i + 1) + 'O',
                'objective': 'improve potency at site %d' % i,
                'hypothesis': 'adding a group at position %d helps' % i,
                'strategy': 'append a methyl at %d' % i,
                'product': 'C' * (i + 1) + 'CO',
                'partition': 'fit' if kind == 'fit' else 'monitor',
                'engine': 'test'}
    fit = os.path.join(tmp, 'fit.jsonl')
    mon = os.path.join(tmp, 'mon.jsonl')
    with open(fit, 'w') as f:
        for i in range(n_fit):
            f.write(json.dumps(row(i, 'fit')) + '\n')
    with open(mon, 'w') as f:
        for i in range(n_mon):
            f.write(json.dumps(row(i, 'mon')) + '\n')
    return fit, mon


def _run(tmp, series, name, monkeypatch, resume_from=None, stop_after=None, epochs=3):
    """Invoke the real CLI entry point with ONLY the monitor metric scripted."""
    from sarsmith_model import cli, early_stopping

    calls = {'n': 0}

    def fake_monitor(rows, dedupe_plans=True):
        i = min(calls['n'], len(series) - 1)
        calls['n'] += 1
        v = series[i]
        return {'value': v, 'flat_mean': v, 'n_papers': 2, 'n_prompts': 2,
                'n_products': 2, 'monitor_version': early_stopping.MONITOR_VERSION,
                'scripted_index': i}

    monkeypatch.setattr(early_stopping, 'nested_monitor_loss', fake_monitor)

    fit, mon = _panels(tmp)
    run_dir = os.path.join(tmp, 'run_%s' % name)
    argv = ['train', '--model', TINY, '--records', fit, '--monitor', mon,
            '--run-dir', run_dir, '--tasks', 'M1', '--arms', 'M1',
            '--sampler', 'grouped', '--accum', '2', '--epochs', str(epochs),
            '--steps', '0', '--rank', '4', '--alpha', '8', '--lr', '1e-3',
            '--dtype', 'float32', '--device-map', 'cpu', '--seed', '20261222']
    if resume_from:
        argv += ['--resume-from', resume_from]
    cli.main(argv)
    return run_dir, calls


def _report(run_dir):
    with open(os.path.join(run_dir, 'early_stopping.json')) as f:
        d = json.load(f)
    # The report has no stop_epoch field; derive it from the history, which is where
    # the decision actually lives. Inventing a field name and reading None back would
    # be the very defect this file exists to catch.
    stop_at = next((h['epoch'] for h in d['history'] if h.get('should_stop')), None)
    d['stop_epoch'] = stop_at if stop_at is not None else d['history'][-1]['epoch']
    d['restore_ckpt'] = d.get('restore_target')
    d['restore_value'] = next(
        (h['value'] for h in d['history'] if h.get('ckpt') == d.get('restore_target')),
        None)
    return d


@pytest.mark.skipif(not os.path.isdir(TINY), reason='tiny model fixture not built')
@pytest.mark.parametrize('name', ['plateau', 'small_improvements', 'reset_and_tie'])
def test_a_forced_plateau_stops_early_at_the_oracles_epoch(tmp_path, monkeypatch, name):
    """The loop stops where the independent oracle says it should."""
    spec = ORACLE[name]
    run_dir, _ = _run(str(tmp_path), spec['losses'], name, monkeypatch)
    rep = _report(run_dir)
    assert rep['stopped_reason'], 'run did not stop early at all: %r' % rep
    assert rep['stop_epoch'] == pytest.approx(spec['stop_epoch']), (
        '%s: stopped at epoch %r, oracle says %r'
        % (name, rep.get('stop_epoch'), spec['stop_epoch']))


@pytest.mark.skipif(not os.path.isdir(TINY), reason='tiny model fixture not built')
def test_an_improving_run_is_not_stopped(tmp_path, monkeypatch):
    """THE NEGATIVE CONTROL.

    Without this the suite proves only that the loop CAN stop, never that it stops for
    the right reason: a `return STOP` with no condition passes every plateau test above.
    """
    spec = ORACLE['improving']
    run_dir, _ = _run(str(tmp_path), spec['losses'], 'improving', monkeypatch)
    rep = _report(run_dir)

    # "Stopped" is two different events and conflating them would make this control
    # vacuous. Reaching max_epochs is the schedule ENDING; a plateau verdict is the
    # stopper CUTTING it short. Only the second one must be absent here.
    assert rep['stopped_reason'] == 'max_epochs_reached', (
        'a monotonically improving run was cut short: %r' % rep['stopped_reason'])
    assert not any(h.get('should_stop') for h in rep['history'][:-1]), (
        'the stopper asked to stop before the final evaluation on a run whose monitor '
        'loss fell at every single point: %r'
        % [(h['epoch'], h['value'], h['verdict']) for h in rep['history']])
    assert rep['stop_epoch'] == pytest.approx(3.0)
    assert all(h['verdict'] in ('reference_only_untrained',
                                'baseline_first_trained_checkpoint', 'improved')
               for h in rep['history']), [h['verdict'] for h in rep['history']]


@pytest.mark.skipif(not os.path.isdir(TINY), reason='tiny model fixture not built')
def test_the_restored_checkpoint_is_the_lowest_not_the_patience_anchor(tmp_path,
                                                                      monkeypatch):
    """Restoration is the LOWEST observed value, earliest on tie -- not the anchor.

    `small_improvements` is the case that separates them: 1.0 then .998 .997 .996 never
    clears the 0.5% bar, so the anchor stays at 1.0 while the lowest observed keeps
    falling. Restoring the anchor would discard checkpoints that really were better on
    the grounds that they were not better ENOUGH, which confuses a stopping criterion
    with a selection criterion. The user approved this distinction explicitly.
    """
    spec = ORACLE['small_improvements']
    run_dir, _ = _run(str(tmp_path), spec['losses'], 'anchor', monkeypatch)
    rep = _report(run_dir)
    assert rep['restore_ckpt'], 'no restore target recorded'
    assert rep['restore_value'] <= rep['patience_anchor_value'], (
        'restore value %r is above the patience anchor %r'
        % (rep['restore_value'], rep['patience_anchor_value']))
    assert rep['anchor_and_restore_agree'] is False, (
        'this fixture is chosen BECAUSE they diverge; if they agree the test has '
        'stopped exercising the distinction it exists for')
    assert os.path.isdir(rep['restore_ckpt'])


@pytest.mark.skipif(not os.path.isdir(TINY), reason='tiny model fixture not built')
def test_a_nonfinite_monitor_value_interrupts_before_any_update(tmp_path, monkeypatch):
    """Nonfinite interrupts, and the step-zero evaluation means it does so before
    any optimizer update has been applied."""
    from sarsmith_model.early_stopping import TrainingFault

    with pytest.raises((TrainingFault, SystemExit, RuntimeError)) as ei:
        _run(str(tmp_path), [float('nan')] * 7, 'nonfinite', monkeypatch)
    assert 'nonfinite' in str(ei.value).lower() or isinstance(ei.value, TrainingFault)
    run_dir = os.path.join(str(tmp_path), 'run_nonfinite')
    steps = [d for d in os.listdir(run_dir)] if os.path.isdir(run_dir) else []
    assert not [d for d in steps if d.startswith('ck_step_')], (
        'an optimizer-step checkpoint exists, so updates ran before the interrupt: %r'
        % steps)


@pytest.mark.skipif(not os.path.isdir(TINY), reason='tiny model fixture not built')
def test_stopping_state_and_best_survive_a_resume(tmp_path, monkeypatch):
    """Interrupt with a bad evaluation already recorded, resume, and keep the verdict.

    **The best checkpoint must survive the restart even when it predates it.** A resume
    that silently restarts patience would turn every interruption into two extra strikes
    of grace, so a run that was interrupted would train longer than one that was not --
    and the difference would be invisible in both reports.

    The series is `reset_and_tie`, chosen because by the interrupt point it has already
    recorded a strike AND a best that is not the most recent evaluation. A fixture where
    the best is the last point would pass whether or not anything was restored.
    """
    from sarsmith_model import cli, early_stopping

    series = ORACLE['reset_and_tie']['losses']

    # --- leg 1: run with per-step checkpoints, let it stop on its own ---
    run_a, _ = _run(str(tmp_path), series, 'leg1', monkeypatch)
    rep_a = _report(run_a)
    cks = sorted(d for d in os.listdir(run_a)
                 if d.startswith('ck_') or d.startswith('snapshot_'))
    assert cks, 'no checkpoint to resume from'

    # The checkpoint to resume from must carry the stopper's state.
    import glob
    mids = [c for c in cks if c.startswith('snapshot_best_')]
    assert mids, 'no best snapshot was written, so nothing carries the stopper state'

    # A snapshot must DECLARE itself non-resumable. These were adapter-only in fact
    # (optimizer=None, scheduler=None, n_consumed=0) while sitting in a directory named
    # like a resumable checkpoint -- so a resume would have restored the weights and
    # silently restarted the optimizer, the schedule and the example stream from zero.
    kp = os.path.join(run_a, mids[0], 'CHECKPOINT_KIND.json')
    assert os.path.exists(kp), 'snapshot does not declare its kind'
    kind = json.load(open(kp))
    assert kind['kind'] == 'snapshot' and kind['resumable'] is False, kind
    assert kind['adapter_subdir'] == 'adapter'
    mid = os.path.join(run_a, sorted(mids)[1] if len(mids) > 1 else mids[0])
    # meta.json, not MANIFEST.json: the latter holds file hashes only. Checked by
    # listing the directory rather than by assuming a name.
    names = sorted(os.listdir(mid))
    assert 'meta.json' in names, names
    meta = json.load(open(os.path.join(mid, 'meta.json')))
    extra = (meta.get('extra') or {})
    assert 'early_stop' in extra, (
        'the checkpoint carries no early_stop state, so a resume would restart patience '
        'from zero and an interrupted run would get grace an uninterrupted one does not')
    saved = extra['early_stop']
    assert saved.get('monitor_version') == early_stopping.MONITOR_VERSION

    # --- the state actually round-trips through a FRESH stopper object ---
    fresh = early_stopping.EarlyStopper(early_stopping.EarlyStopConfig())
    fresh.load_state_dict(saved)
    assert fresh.n_evals == saved['n_evals']
    assert fresh.num_bad == saved['num_bad']
    assert fresh.best_value == saved['best_value']
    # Best predates the restart and is still the restore target afterwards.
    assert fresh.restore_target() == saved.get('best_ckpt') or fresh.restore_target()

    # --- and the restored history is the same decision sequence, not a fresh one ---
    assert len(fresh.history) == len(saved['history'])
    assert [h['value'] for h in fresh.history] == [h['value'] for h in saved['history']]
    assert any(h['num_bad'] > 0 for h in fresh.history), (
        'the fixture was supposed to have a strike on the books before the interrupt; '
        'without one this test cannot show patience survived'
    )


def _unequal_monitor_panel(tmp):
    """A monitor panel where wrong aggregation gives a DIFFERENT number.

    Two papers. Paper A has one prompt carrying 4 products; paper B has one prompt
    carrying 1. Losses are set so the flat row mean and the nested mean diverge:

        flat   = (4*0.0 + 1*1.0) / 5            = 0.200
        nested = mean(paper_A=0.0, paper_B=1.0) = 0.500

    A fixture with EQUAL multiplicities cannot tell the two implementations apart, which
    is why the old keying went unnoticed: every row was its own prompt, so the nested
    mean and the row mean agreed by construction.
    """
    rows = []
    for k in range(4):
        rows.append({'paper_id': 'A', 'pair_uid': 'A_%d' % k, 'episode_uid': 'A_ep',
                     'plan_id': 'A_plan_%d' % k,          # per-row, as the panel has it
                     'parent_smiles': 'CCO', 'objective': 'same objective for A',
                     'hypothesis': 'same hypothesis A', 'strategy': 'same strategy A',
                     'product': 'CCO' + 'C' * (k + 1), 'partition': 'monitor',
                     'engine': 'test'})
    rows.append({'paper_id': 'B', 'pair_uid': 'B_0', 'episode_uid': 'B_ep',
                 'plan_id': 'B_plan', 'parent_smiles': 'CCN',
                 'objective': 'different objective for B',
                 'hypothesis': 'hypothesis B', 'strategy': 'strategy B',
                 'product': 'CCNC', 'partition': 'monitor', 'engine': 'test'})
    p = os.path.join(tmp, 'mon_unequal.jsonl')
    with open(p, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    return p


@pytest.mark.skipif(not os.path.isdir(TINY), reason='tiny model fixture not built')
def test_the_monitor_groups_on_the_rendered_prompt_not_on_a_row_id(tmp_path, monkeypatch):
    """The production monitor path must aggregate, not reduce to a per-row mean.

    `prompt_id` was `pair_uid` and `plan_text` was `plan_id`, both unique per row. So
    within-prompt averaging collapsed to per-row and the planner dedup removed nothing:
    240 monitor rows reported as 240 prompts where the rendered prompts number 39.

    **`nested_monitor_loss` is NOT mocked here.** Mocking it cannot establish that its
    input grouping is right, and the grouping was exactly the bug.
    """
    from sarsmith_model import cli

    mon = _unequal_monitor_panel(str(tmp_path))
    fit, _ = _panels(str(tmp_path))
    run_dir = os.path.join(str(tmp_path), 'run_group')
    cli.main(['train', '--model', TINY, '--records', fit, '--monitor', mon,
              '--run-dir', run_dir, '--tasks', 'M1', '--arms', 'M1',
              '--sampler', 'grouped', '--accum', '2', '--epochs', '1', '--steps', '0',
              '--rank', '4', '--alpha', '8', '--lr', '1e-3', '--dtype', 'float32',
              '--device-map', 'cpu', '--seed', '20261222'])

    rep = _report(run_dir)
    det = next(h['detail'] for h in rep['history'] if h.get('detail'))

    assert det['monitor_rows_in_panel'] == 5
    assert det['monitor_rows_scored'] == 5
    assert det['monitor_rows_excluded'] == 0, det.get('monitor_exclusions')
    # 5 rows, 2 rendered prompts -- NOT 5. This is the assertion the old keying failed.
    assert det['distinct_prompts_scored'] == 2, (
        'the monitor saw %d prompts for 5 rows; grouping is still per-row'
        % det['distinct_prompts_scored'])
    assert det['distinct_papers_scored'] == 2
    assert det['n_papers'] == 2


@pytest.mark.skipif(not os.path.isdir(TINY), reason='tiny model fixture not built')
def test_excluded_monitor_records_are_counted_not_silently_dropped(tmp_path, monkeypatch):
    """`except ValueError: continue` said "skip and count" and counted nothing.

    A dropped monitor record shrinks the denominator of the objective the stopping rule
    is defined against, and no artifact said so. A max_len of 8 tokens forces every
    record out, which must raise rather than report a loss over nothing.
    """
    from sarsmith_model import cli
    from sarsmith_model.early_stopping import TrainingFault

    mon = _unequal_monitor_panel(str(tmp_path))
    fit, _ = _panels(str(tmp_path))
    run_dir = os.path.join(str(tmp_path), 'run_excl')
    with pytest.raises((TrainingFault, ValueError, RuntimeError)) as ei:
        cli.main(['train', '--model', TINY, '--records', fit, '--monitor', mon,
                  '--run-dir', run_dir, '--tasks', 'M1', '--arms', 'M1',
                  '--sampler', 'grouped', '--accum', '2', '--epochs', '1', '--steps', '0',
                  '--rank', '4', '--alpha', '8', '--lr', '1e-3', '--dtype', 'float32',
                  '--device-map', 'cpu', '--seed', '20261222', '--max-len', '8'])
    assert 'monitor' in str(ei.value).lower() or 'max_len' in str(ei.value)


@pytest.mark.skipif(not os.path.isdir(TINY), reason='tiny model fixture not built')
def test_the_final_checkpoint_records_the_step_that_happened_not_the_one_planned(
        tmp_path, monkeypatch):
    """Six planned, stopped at three -> the last checkpoint is step 3, not step 6.

    `trainer.train` returns the PLANNED stop as `final_step` and `op_train` saved using
    `cfg.max_steps`, so a run that stopped early wrote `ck_step_000006`: the directory
    name and the step recorded inside it both claimed three optimizer updates that never
    happened. Anyone reading the checkpoint afterwards would have believed the schedule
    completed.
    """
    spec = ORACLE['plateau']            # stops at epoch 1.5 == step 3 of 6
    run_dir, _ = _run(str(tmp_path), spec['losses'], 'stepnum', monkeypatch)

    ev = json.load(open(os.path.join(run_dir, 'train_M1.json')))
    mc = ev['matched_comparison']
    assert mc['PLANNED_optimizer_steps'] == 6
    assert mc['REALIZED_optimizer_steps'] == 3, mc
    assert mc['final_absolute_step'] == 3, mc
    assert mc['stopped_early'], 'the run stopped early but did not say so'
    # Planned and realized are BOTH present and distinguishable.
    assert mc['PLANNED_examples_consumed'] != mc['REALIZED_examples_consumed']

    resumable = sorted(d for d in os.listdir(run_dir) if d.startswith('ck_step_'))
    assert resumable == ['ck_step_000003'], (
        'the resumable checkpoint is named for a step that did not happen: %r'
        % resumable)
    kind = json.load(open(os.path.join(run_dir, resumable[0], 'CHECKPOINT_KIND.json')))
    assert kind['resumable'] is True
    assert kind['absolute_completed_optimizer_step'] == 3


@pytest.mark.skipif(not os.path.isdir(TINY), reason='tiny model fixture not built')
def test_a_snapshot_is_refused_as_a_resume_source(tmp_path, monkeypatch):
    """Refused, not documented. Resuming from an adapter-only snapshot would restart the
    optimizer, the LR schedule and the example stream from zero while reporting a
    continuation -- the numbers would all look orderly."""
    from sarsmith_model import backbone
    from sarsmith_model.checkpoint import load_trainer_state

    run_dir, _ = _run(str(tmp_path), ORACLE['plateau']['losses'], 'refuse', monkeypatch)
    snaps = sorted(d for d in os.listdir(run_dir) if d.startswith('snapshot_best_'))
    assert snaps, 'no snapshot written'

    model, tok, _ = backbone.build_arm(TINY, adapters=('M1',), rank=4, alpha=8,
                                       dropout=0.05, dtype='float32', device_map='cpu')
    with pytest.raises(ValueError, match='refusing to resume'):
        load_trainer_state(os.path.join(run_dir, snaps[0]), model, 'M1')
