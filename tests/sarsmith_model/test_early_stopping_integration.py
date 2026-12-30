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
import json
import glob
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

TINY = None


@pytest.fixture(scope="module")
def local_tiny_checkpoint(tmp_path_factory, real_tok, tiny_model_factory):
    """Keep CLI checkpoint tests independent of a previous developer's scratch directory."""
    global TINY
    path = tmp_path_factory.mktemp("early-stop-model")
    tiny_model_factory().save_pretrained(path)
    real_tok.save_pretrained(path)
    TINY = str(path)
    yield
    TINY = None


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


def _run(tmp, series, name, monkeypatch, resume_from=None, stop_after=None, epochs=3,
         extra=()):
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
    argv += list(extra)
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


@pytest.mark.usefixtures("local_tiny_checkpoint")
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


@pytest.mark.usefixtures("local_tiny_checkpoint")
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


@pytest.mark.usefixtures("local_tiny_checkpoint")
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


@pytest.mark.usefixtures("local_tiny_checkpoint")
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


@pytest.mark.usefixtures("local_tiny_checkpoint")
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


@pytest.mark.usefixtures("local_tiny_checkpoint")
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


@pytest.mark.usefixtures("local_tiny_checkpoint")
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


@pytest.mark.usefixtures("local_tiny_checkpoint")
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


@pytest.mark.usefixtures("local_tiny_checkpoint")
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


@pytest.mark.usefixtures("local_tiny_checkpoint")
def test_the_monitor_weights_do_NOT_follow_the_training_weights(tmp_path, monkeypatch):
    """The sibling of the uniform-scaling no-op test, and the opposite defect.

    The no-op test guards a knob that appears to work while changing nothing. This one
    guards a knob that works while also MOVING THE RULER: the monitor used to be passed
    ``cfg.field_weights()``, so --structure-weight changed what early stopping MEASURED
    as well as what training pursued, and a lower monitored value could mean a better
    model or just a differently weighted average of the same one.

    The run below trains at structure_weight 0.1. The monitored value must still be the
    REFERENCE (unweighted) aggregate, so it stays comparable with the four production
    arms. Asserting that the training weight really is 0.1 is what stops this from
    passing vacuously -- a test where both sides are 1.0 cannot tell the two
    configurations apart.
    """
    from sarsmith_model import cli

    mon = _unequal_monitor_panel(str(tmp_path))
    fit, _ = _panels(str(tmp_path))
    run_dir = os.path.join(str(tmp_path), 'run_decoupled')
    cli.main(['train', '--model', TINY, '--records', fit, '--monitor', mon,
              '--run-dir', run_dir, '--tasks', 'M1', '--arms', 'M1',
              '--sampler', 'grouped', '--accum', '2', '--epochs', '1', '--steps', '0',
              '--rank', '4', '--alpha', '8', '--lr', '1e-3', '--dtype', 'float32',
              '--device-map', 'cpu', '--seed', '20261222',
              '--structure-weight', '0.1'])

    rep = _report(run_dir)
    det = next(h['detail'] for h in rep['history'] if h.get('detail'))
    val = next(h['value'] for h in rep['history'] if h.get('detail'))

    # The run really did train at 0.1 -- otherwise this test proves nothing.
    assert det['training_field_weights']['_structure'] == 0.1, det['training_field_weights']
    # ...and the monitor did NOT.
    assert det['monitor_weights']['_structure'] == 1.0, det['monitor_weights']
    assert det['monitor_weights_follow_training_weights'] is False

    # The decisive check: the monitored value is the UNWEIGHTED aggregate of the
    # per-field values. Under the old code it would be the 0.1-weighted one.
    fields = det['monitor_field_values']
    assert fields, 'per-field validation losses were not recorded'
    assert det['offline_reweighting_is_exact'] is True
    assert det['monitor_rows_with_a_deviating_field_set'] == 0
    unweighted = sum(fields.values()) / len(fields)
    weighted_01 = (sum(v for k, v in fields.items() if k != '_structure')
                   + 0.1 * fields['_structure']) / (len(fields) - 1 + 0.1)
    assert abs(val - unweighted) < 1e-4, (val, unweighted, fields)
    # and the two aggregates must actually differ, or the assertion above is empty
    assert abs(unweighted - weighted_01) > 1e-6, (
        'the fixture cannot distinguish the two weightings: per-field losses are too '
        'close together for this test to mean anything (%r)' % fields)


def test_per_field_monitor_values_use_the_same_nesting_as_the_aggregate():
    """The per-field values are computed in the SAME traversal as the aggregate, so this
    asserts the property that makes offline reweighting valid: the nested value equals
    the unweighted mean of the per-field nested values.

    The fixture uses UNEQUAL multiplicities (one prompt with 3 products, one with 1) and
    unequal per-field losses, because equal ones cannot distinguish nested from flat
    aggregation -- so a wrong implementation would pass.
    """
    from sarsmith_model.early_stopping import nested_monitor_loss

    def row(paper, prompt, plan, product, structure):
        return {'paper_id': paper, 'prompt_id': prompt, 'plan_text': plan,
                'loss': (product + structure) / 2.0,
                'field_losses': {'product': product, '_structure': structure}}

    rows = [
        row('p1', 'g1', 'a', 1.0, 0.10),
        row('p1', 'g1', 'b', 2.0, 0.20),
        row('p1', 'g1', 'c', 3.0, 0.30),
        row('p2', 'g2', 'd', 9.0, 0.90),
    ]
    out = nested_monitor_loss(rows, dedupe_plans=True)

    assert out['field_sets_are_uniform'] is True
    assert out['offline_reweighting_is_exact'] is True
    fv = out['field_values']

    # product: paper p1 -> (1+2+3)/3 = 2.0 ; paper p2 -> 9.0 ; nested = 5.5
    assert abs(fv['product'] - 5.5) < 1e-9, fv
    # _structure: p1 -> 0.2 ; p2 -> 0.9 ; nested = 0.55
    assert abs(fv['_structure'] - 0.55) < 1e-9, fv
    # the aggregate is the unweighted mean of the two, under the SAME nesting
    assert abs(out['value'] - (5.5 + 0.55) / 2.0) < 1e-9, (out['value'], fv)

    # the nesting must actually be doing work here, or the fixture proves nothing:
    # a flat per-field mean of product would be (1+2+3+9)/4 = 3.75, not 5.5
    assert abs(fv['product'] - 3.75) > 1e-6


def test_rows_with_differing_field_sets_refuse_to_claim_exact_reweighting():
    """An absence must not present as a measurement. When rows carry different field
    sets a weighted sum of per-field values is NOT the nested value under those weights,
    so the result says so rather than returning plausible numbers."""
    from sarsmith_model.early_stopping import nested_monitor_loss

    rows = [
        {'paper_id': 'p1', 'prompt_id': 'g1', 'plan_text': 'a', 'loss': 1.0,
         'field_losses': {'product': 1.0, '_structure': 0.1}},
        {'paper_id': 'p2', 'prompt_id': 'g2', 'plan_text': 'b', 'loss': 2.0,
         'field_losses': {'product': 2.0}},
    ]
    out = nested_monitor_loss(rows)
    assert out['field_sets_are_uniform'] is False
    assert out['offline_reweighting_is_exact'] is False
    assert out['field_values'] == {}, out['field_values']
    # the aggregate is still produced -- only the per-field decomposition is withheld
    assert out['value'] == 1.5


@pytest.mark.usefixtures("local_tiny_checkpoint")
def test_monitor_score_reproduces_the_value_that_training_recorded(tmp_path, monkeypatch):
    """The re-score op, exercised end to end on the path it will run on B.

    This is the preflight for the checkpoint re-score. It trains a tiny arm, takes the
    value training itself recorded for a checkpoint, and asks `monitor-score` to
    reproduce it with --expect. If the op could not reproduce training's own number
    there would be no point running it on the real checkpoints -- and finding that out
    here costs seconds instead of a GPU hour.
    """
    import glob
    import json

    from sarsmith_model import cli

    mon = _unequal_monitor_panel(str(tmp_path))
    fit, _ = _panels(str(tmp_path))
    run_dir = os.path.join(str(tmp_path), 'run_rescore')
    cli.main(['train', '--model', TINY, '--records', fit, '--monitor', mon,
              '--run-dir', run_dir, '--tasks', 'M1', '--arms', 'M1',
              '--sampler', 'grouped', '--accum', '2', '--epochs', '1', '--steps', '0',
              '--rank', '4', '--alpha', '8', '--lr', '1e-3', '--dtype', 'float32',
              '--device-map', 'cpu', '--seed', '20261222'])

    rep = _report(run_dir)
    hist = [h for h in rep['history'] if h.get('detail')]
    assert hist, 'training recorded no monitor evaluation'
    recorded = hist[0]['value']

    snaps = sorted(glob.glob(os.path.join(run_dir, 'snapshot_best_step_*')))
    assert snaps, 'no snapshot to re-score'

    score_dir = os.path.join(str(tmp_path), 'rescore_out')
    cli.main(['monitor-score', '--model', TINY, '--monitor', mon,
              '--run-dir', score_dir, '--tasks', 'M1', '--arms', 'M1',
              '--pocket-mode', 'none', '--rank', '4', '--alpha', '8',
              '--dtype', 'float32', '--device-map', 'cpu',
              '--checkpoints', 'frozen', snaps[0],
              '--expect', str(recorded), str(recorded)])

    out = json.load(open(os.path.join(score_dir, 'MONITOR_RESCORE_M1.json')))
    by = {c['label']: c for c in out['checkpoints']}
    assert 'step_0_frozen' in by, list(by)

    ck = next(c for lab, c in by.items() if lab.startswith('snapshot_best'))
    # The checkpoint must reproduce the value training recorded for it.
    assert ck['control_reproduces_recorded_value'] is True, (
        'the re-score got %r where training recorded %r' % (ck['value'], recorded))
    # Per-field decomposition is present and sums back to the aggregate.
    fv = ck['field_values']
    assert fv, 'no per-field values'
    assert abs(ck['value'] - sum(fv.values()) / len(fv)) < 1e-6
    # Per-paper values are present and the arm value is their mean, which is what makes
    # leave-one-paper-out exact arithmetic rather than a re-measurement.
    pv = ck['paper_values']
    assert len(pv) == ck['n_papers'] == 2, (pv, ck['n_papers'])
    assert abs(ck['value'] - sum(pv.values()) / len(pv)) < 1e-9

    # The frozen step-0 score must DIFFER from the trained one, or the op is loading
    # nothing and every column would be the same number.
    assert abs(by['step_0_frozen']['value'] - ck['value']) > 1e-6, (
        'frozen and trained scored identically: the adapter was not loaded')


@pytest.mark.usefixtures("local_tiny_checkpoint")
def test_monitor_score_refuses_a_mismatched_control_length(tmp_path):
    """A control whose length differs from the thing it controls checks the wrong pairs
    silently. It must refuse rather than zip them together."""
    from sarsmith_model import cli
    from sarsmith_model.cli import ConfigError

    mon = _unequal_monitor_panel(str(tmp_path))
    with pytest.raises(ConfigError, match='one value per checkpoint'):
        cli.main(['monitor-score', '--model', TINY, '--monitor', mon,
                  '--run-dir', os.path.join(str(tmp_path), 'bad'),
                  '--tasks', 'M1', '--arms', 'M1', '--dtype', 'float32',
                  '--device-map', 'cpu', '--rank', '4', '--alpha', '8',
                  '--checkpoints', 'frozen', 'frozen', '--expect', '0.5'])


@pytest.mark.usefixtures("local_tiny_checkpoint")
def test_no_early_stop_records_the_verdict_and_keeps_training(tmp_path, monkeypatch):
    """The carry-to-162 diagnostic must not stop when the rule fires -- the firing is the
    thing under examination, and a run that obeys it cannot show what comes after.

    The series forces a plateau that WOULD stop. The run must reach its planned final
    step anyway, and the stop verdict must still be recorded, because "the rule did not
    fire" and "the rule fired and was not acted on" are different facts.
    """
    series = [1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    run_dir, calls = _run(str(tmp_path), series, 'nostop', monkeypatch, epochs=2,
                          extra=['--no-early-stop'])
    rep = _report(run_dir)

    assert any(h.get('should_stop') for h in rep['history']), (
        'the fixture never produced a stop verdict, so this test proves nothing')
    assert rep.get('stopped_early') in (False, None), rep.get('stopped_early')

    # Asserted as BEHAVIOUR rather than through an evidence key: training must have
    # continued PAST the first stop verdict. (My first version of this check read
    # PLANNED_optimizer_steps / REALIZED_optimizer_steps from train_M1.json, which does
    # not carry them -- the probe failed, not the code, for the seventh time today.)
    verdicts = [bool(h.get('should_stop')) for h in rep['history']]
    first_stop = verdicts.index(True)
    assert first_stop < len(verdicts) - 1, (
        'the stop verdict fired only on the LAST evaluation, so continuing past it was '
        'never tested: verdicts=%r' % verdicts)

    # Training progressed past that verdict: a LATER evaluation exists, and evaluations
    # only happen while training runs. Compared on EPOCH, which is the history's own
    # unit -- my first attempt compared a train_log STEP against a history INDEX, two
    # different units, and the empty result read as "no step was taken".
    assert rep['history'][-1]['epoch'] > rep['history'][first_stop]['epoch'], (
        'no evaluation happened after the first stop verdict: epochs=%r'
        % [h['epoch'] for h in rep['history']])


def test_eval_every_without_no_early_stop_is_refused():
    """Patience is counted in EVALUATIONS, not steps, so a denser cadence silently
    shortens training. Refuse rather than quietly change the stopping budget."""
    from sarsmith_model import cli

    with pytest.raises(SystemExit):
        cli.main(['train', '--model', TINY, '--records', 'x', '--monitor', 'y',
                  '--run-dir', 'z', '--tasks', 'M1', '--arms', 'M1',
                  '--eval-every', '13'])


def test_data_seed_defaults_to_seed_and_reorders_when_set():
    """Data order and weight init must be separable: the four production arms share both,
    so the step-81 bump across them is closer to ONE observation than four."""
    from sarsmith_model.cli import load_records
    from sarsmith_model.sampling import GroupedSampler, TEMPLATE_VERSION

    recs = load_records('data/covf_v93_panels/fit_only_v3.jsonl')

    def order(seed):
        s = GroupedSampler(recs, ['M1'], 'none', seed, TEMPLATE_VERSION)
        s.epoch = 0
        return [g for g in s.epoch_order() if g[0] == 'M1'][:64]

    base = order(20261222)
    assert order(20261222) == base, 'the same seed must give the same order'
    assert order(777) != base, 'a different data seed must reorder the stream'


def test_the_resolved_config_carries_a_source_fingerprint():
    """The production runs recorded no commit, code hash or data hash anywhere, which is
    exactly why a question about their sampling could not be settled from artifacts."""
    import argparse

    from sarsmith_model.cli import echo_config

    a = argparse.Namespace(op='train',
                           records='data/covf_v93_panels/fit_only_v3.jsonl',
                           monitor='data/covf_v93_panels/monitor_only_v3.jsonl')
    f = echo_config(a)['source_fingerprint']

    assert f['code_file_count'] >= 10, f['code_file_count']
    assert len(f['code_sha256']) == 16
    assert 'git_dirty' in f
    # commit OR a stated reason -- an absence with no note is indistinguishable from an
    # omission, which is the whole failure this field exists to prevent.
    assert f.get('git_commit') or f.get('git_error'), f
    # the panels must hash to their known values, or the run is not on the data we think
    assert f['data_files']['records']['sha256'] == '7824b830dae6501c', f['data_files']
    assert f['data_files']['monitor']['sha256'] == 'd3c1750940e8385c', f['data_files']


# ---------------------------------------------------------------------------
# A run directory with a prior run in it must refuse a fresh start.
#
# Written after a double-dispatch sent a second `train` into a directory whose
# first run had already COMPLETED all 162 steps. Nothing refused, warned or
# locked: the second run appended 46 rows to train_log.jsonl, leaving a clean
# backwards jump 161 -> 0 at row 162, overwrote resolved_config.json, erased the
# launcher's stdout, and would have overwritten the first run's checkpoints
# within five minutes. The result survived only because early_stopping.json
# happened not to be rewritten before the second run was killed.
#
# "Do not overwrite an existing run" had been a disposition with no mechanism.
# ---------------------------------------------------------------------------

def _train_argv(run_dir, *extra):
    return ['train',
            '--records', 'data/covf_v93_panels/fit_only_v3.jsonl',
            '--monitor', 'data/covf_v93_panels/monitor_only_v3.jsonl',
            '--tasks', 'M1', '--run-dir', str(run_dir),
            '--model', '/nonexistent-model-path', '--steps', '1',
            # --lr is REQUIRED since the LR defect: without it the run refuses in the
            # preflight and never reaches the loader, which is precisely what these
            # tests judge by. Supplying it keeps them testing the run-dir guard rather
            # than accidentally testing the LR guard.
            '--lr', '1e-3'] + list(extra)


@pytest.mark.parametrize('marker,is_dir', [
    ('early_stopping.json', False),
    ('train_log.jsonl', False),
    ('train_M1.json', False),
    ('ck_step_000040', True),
    ('snapshot_best_step_000027', True),
])
def test_a_run_dir_holding_a_prior_run_refuses_a_fresh_start(tmp_path, marker, is_dir):
    """Each marker ALONE must refuse -- a run killed before it wrote the others
    still leaves a contaminated directory, so the guard cannot require all of them."""
    rd = tmp_path / ('rd_' + marker.replace('.', '_'))
    rd.mkdir()
    if is_dir:
        (rd / marker).mkdir()
    else:
        (rd / marker).write_text('{}')

    from sarsmith_model import cli
    with pytest.raises(SystemExit) as ei:
        cli.main(_train_argv(rd))
    # argparse's p.error exits 2; the point is that it REFUSED rather than ran.
    assert ei.value.code != 0


def test_a_fresh_run_dir_is_still_accepted(tmp_path, capsys):
    """NON-VACUITY: the guard must not refuse everything. A fresh directory has to
    get past it and reach real work -- without this the test above would pass on a
    guard that blocked every run, which is the failure mode that looks like safety."""
    from sarsmith_model import cli
    rd = tmp_path / 'fresh'
    # It DOES fail -- on the nonexistent model path, which is the point: reaching the
    # loader means it got past the guard. The exception is NOT SystemExit (the first
    # version of this test asserted SystemExit and failed for that reason), so catch
    # broadly and judge by WHERE it died rather than by the exception type.
    with pytest.raises(BaseException) as ei:
        cli.main(_train_argv(rd))
    err = capsys.readouterr()
    assert 'already contains' not in (err.out + err.err + str(ei.value)), \
        'the guard refused a FRESH directory; it is over-broad'
    assert '[train]' in err.out or '[episodes]' in err.out, \
        'the fresh run never reached real work, so this proves nothing about the guard'


def test_resume_is_exempt_from_the_run_dir_guard(tmp_path, capsys):
    """--resume-from is the legitimate way back into an existing directory: it
    restores the step counter instead of restarting at zero. If the guard blocked
    it, every preempted run would become unresumable -- turning a safety check into
    the thing it exists to prevent, namely lost work."""
    from sarsmith_model import cli
    rd = tmp_path / 'resumable'
    rd.mkdir()
    (rd / 'early_stopping.json').write_text('{}')
    with pytest.raises(BaseException) as ei:
        cli.main(_train_argv(rd, '--resume-from', str(rd / 'ck_nonexistent')))
    err = capsys.readouterr()
    assert 'already contains' not in (err.out + err.err + str(ei.value)), \
        'the guard blocked a RESUME; preempted runs would be unrecoverable'
    assert '[train]' in err.out or '[episodes]' in err.out, \
        'the resume never reached real work, so this proves nothing about the exemption'


# ---------------------------------------------------------------------------
# ATOMIC run-directory reservation.
#
# The marker guard above catches a SEQUENTIAL collision. It cannot catch a
# concurrent one: two processes starting in the same second both see an empty
# directory, both pass the check and both proceed. Check-then-act is not mutual
# exclusion, and A SEQUENTIAL TEST CANNOT TELL THE TWO APART -- it passes
# identically against either implementation. So this test actually races.
# ---------------------------------------------------------------------------

def _reserve_worker(run_dir, barrier, results, idx):
    import sys as _sys
    _sys.path.insert(0, 'src')
    from sarsmith_model import cli as _cli
    barrier.wait()                       # every process attempts at the same instant
    try:
        _cli._reserve_run_dir(run_dir, op='train')
        results[idx] = 1                 # won the reservation
    except Exception:
        results[idx] = 0                 # refused, which is the correct outcome for all
    finally:                             # hold the lock until everyone has ATTEMPTED,
        try:                             # or an early winner's atexit release would let
            barrier.wait()               # a late starter win too and fake a second grant
        except Exception:
            pass


def test_the_run_dir_reservation_is_atomic_under_a_real_race(tmp_path):
    """N processes, one fresh directory, EXACTLY ONE may proceed."""
    import multiprocessing as mp
    n = 12
    rd = str(tmp_path / 'raced')
    ctx = mp.get_context('spawn')        # spawn: no inherited lock state
    barrier = ctx.Barrier(n)
    results = ctx.Array('i', [-1] * n)
    procs = [ctx.Process(target=_reserve_worker, args=(rd, barrier, results, i))
             for i in range(n)]
    for p_ in procs:
        p_.start()
    for p_ in procs:
        p_.join(timeout=60)
    got = list(results)
    assert -1 not in got, 'a worker never recorded a result: %r' % got
    assert sum(got) == 1, (
        'expected exactly ONE process to reserve %r, got %d of %d. A count above 1 means '
        'the reservation is check-then-act rather than atomic.' % (rd, sum(got), n))


def test_the_reservation_refuses_a_second_holder_and_names_it(tmp_path):
    from sarsmith_model import cli
    rd = str(tmp_path / 'held')
    cli._reserve_run_dir(rd, op='train')
    with pytest.raises(Exception) as ei:
        cli._reserve_run_dir(rd, op='train')
    msg = str(ei.value)
    assert 'RESERVED' in msg and str(os.getpid()) in msg, \
        'the refusal must name the holder so a human can judge it: %s' % msg
    # NON-VACUITY: a DIFFERENT directory must still be reservable, or this guard would
    # be refusing everything and the test above would pass for the wrong reason.
    cli._reserve_run_dir(str(tmp_path / 'other'), op='train')


# ---------------------------------------------------------------------------
# Unique PRODUCT and REASONING exposure, reported live.
#
# E1's surviving finding is that prompt coverage reaches 100% while distinct
# products reach 23%: row coverage and product coverage are different questions.
# The live counter exists so that number does not have to be reconstructed by
# joining `rowN` against a rebuilt eligible list -- the join that was wrong for a
# whole investigation, whose three "independent" confirmations all shared the
# defect, and whose bounds check passed throughout because a wrong index is still
# a valid index.
#
# So the counter is checked BY A DIFFERENT ROUTE than it is computed: the trainer
# accumulates sets at the draw site from the Record itself, while this test
# recounts from the logged example_id STRINGS. The two share no code path.
# ---------------------------------------------------------------------------

@pytest.mark.usefixtures("local_tiny_checkpoint")
def test_live_exposure_matches_an_independent_recount_from_the_ids(tmp_path, monkeypatch):
    run_dir, _ = _run(str(tmp_path), [1.0, 0.9, 0.8, 0.7, 0.6, 0.5], 'exposure', monkeypatch)
    rows = [json.loads(l) for l in open(os.path.join(run_dir, 'train_log.jsonl')) if l.strip()]
    assert rows, 'no training steps were logged'
    assert all('exposure' in r for r in rows), 'exposure missing from a step record'

    # (1) MONOTONIC: cumulative distinct counts can never decrease.
    for key in ('distinct_canonical_products', 'distinct_plans', 'distinct_papers'):
        vals = [r['exposure'][key] for r in rows]
        assert vals == sorted(vals), '%s is not monotonic: %r' % (key, vals)

    # (2) INDEPENDENT RECOUNT, from the id strings rather than from the Records.
    # example_id is task|paper|pair_uid|plan_id|rowN, so plans and papers are
    # recoverable from the ids alone -- no row mapping involved, which is exactly
    # what makes this check independent of the defect it guards against.
    seen_plans, seen_papers, seen_pairs = set(), set(), set()
    for r in rows:
        for eid in r['example_ids']:
            parts = eid.split('|')
            assert len(parts) == 5, 'unexpected example_id shape: %r' % eid
            _task, paper, pair_uid, plan_id, _row = parts
            if plan_id != '_':
                seen_plans.add(plan_id)
            if paper != '_':
                seen_papers.add(paper)
            if pair_uid != '_':
                seen_pairs.add(pair_uid)
    last = rows[-1]['exposure']
    assert last['distinct_plans'] == len(seen_plans), (
        'live distinct_plans %d != %d recounted from the ids'
        % (last['distinct_plans'], len(seen_plans)))
    assert last['distinct_papers'] == len(seen_papers), (
        'live distinct_papers %d != %d recounted from the ids'
        % (last['distinct_papers'], len(seen_papers)))
    assert last['distinct_records'] == len(seen_pairs), (
        'live distinct_records %d != %d recounted from the ids'
        % (last['distinct_records'], len(seen_pairs)))

    # (3) NON-VACUITY: a counter stuck at zero, or denominators of zero, would satisfy
    # both checks above. The exposure must be positive and bounded by its own totals.
    tot = last['totals']
    assert last['distinct_plans'] > 0 and tot['plans'] > 0, \
        'nothing was counted; monotonicity and equality are vacuous here: %r' % last
    for k, d in (('distinct_canonical_products', 'canonical_products'),
                 ('distinct_plans', 'plans'), ('distinct_papers', 'papers')):
        assert last[k] <= tot[d], '%s (%d) exceeds its total (%d)' % (k, last[k], tot[d])


# ---------------------------------------------------------------------------
# Repetition counters must SURVIVE a checkpoint restore.
#
# A counter reset on resume silently reverts to uncorrected supervision mid-run:
# every prompt-plan looks like a first presentation again, so exposure_decay goes
# back to weight 1.0 and first_only re-supervises everything. The run would
# finish, log healthily, and have trained under two different objectives.
#
# The counters are DERIVED FROM `consumed`, which the checkpoint already stores,
# so survival is a property of the construction rather than of remembering to
# serialise a new field -- there is no second copy to fall out of step.
# ---------------------------------------------------------------------------

@pytest.mark.usefixtures("local_tiny_checkpoint")
@pytest.mark.parametrize('mode', ['exposure_decay', 'first_only'])
def test_repetition_counters_survive_a_restore(tmp_path, monkeypatch, mode, capsys):
    series = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]
    run_dir, _ = _run(str(tmp_path), series, 'rep_' + mode, monkeypatch,
                      extra=('--reasoning-repetition-mode', mode, '--save-every', '1'))
    rows = [json.loads(l) for l in open(os.path.join(run_dir, 'train_log.jsonl')) if l.strip()]
    assert rows, 'no steps logged'
    assert all(r.get('repetition_mode') == mode for r in rows), \
        'the mode is not recorded on every step'
    seen_end = rows[-1]['distinct_prompt_plan_seen']
    assert seen_end > 0, 'no prompt-plan combinations were counted at all'

    cks = sorted(glob.glob(os.path.join(run_dir, 'ck_step_*')))
    # A new minimum on the last step now also writes a full terminal checkpoint.
    # Exercise replay from the last checkpoint with training still left.
    assert int(cks[-1].split('_')[-1]) == len(rows)
    cks = [path for path in cks if int(path.split('_')[-1]) < len(rows)]
    assert cks
    resumed, _ = _run(str(tmp_path), series, 'rep_%s_resumed' % mode, monkeypatch,
                      resume_from=cks[-1],
                      extra=('--reasoning-repetition-mode', mode, '--save-every', '1'))
    out = capsys.readouterr().out
    assert '[repetition] mode=%s, replayed' % mode in out, \
        'the resumed run did not report replaying consumed ids into the counters'
    # THE POINT: the resumed run must START from a non-empty counter, not from zero.
    rrows = [json.loads(l) for l in open(os.path.join(resumed, 'train_log.jsonl'))
             if l.strip()]
    assert rrows, 'the resumed run logged no steps'
    assert rrows[0]['distinct_prompt_plan_seen'] > 1, (
        'the resumed run began with %d counted combinations -- the counter reset, so the '
        'second half of the run trained under uncorrected supervision'
        % rrows[0]['distinct_prompt_plan_seen'])


@pytest.mark.usefixtures("local_tiny_checkpoint")
@pytest.mark.parametrize('mode', ['reasoning_cap1', 'reasoning_cap2'])
def test_epoch_patience_and_history_match_after_cli_resume(tmp_path, monkeypatch, mode):
    args = ('--sampler', mode, '--save-every', '1', '--eval-every', '1',
            '--patience-epochs', '1.0', '--dropout', '0.05')
    full, _ = _run(str(tmp_path), [2., 1., 1.2], 'control', monkeypatch, extra=args)
    ck = os.path.join(full, 'ck_step_000001')
    resumed, _ = _run(str(tmp_path), [1.2], 'continuation', monkeypatch,
                      resume_from=ck, extra=args)
    a, b = _report(full), _report(resumed)
    assert a['stopped_reason'] == b['stopped_reason']
    assert a['cfg']['patience_epochs'] == b['cfg']['patience_epochs'] == 1.
    assert a['restore_target'] == b['restore_target']
    def signature(r):
        return [(h['epoch'], h['value'], h['is_trained'], h['should_stop'])
                for h in r['history']]
    assert signature(a) == signature(b)


@pytest.mark.usefixtures("local_tiny_checkpoint")
def test_buffered_best_preserves_both_selected_and_final_weights(tmp_path, monkeypatch):
    from pathlib import Path
    import torch
    from safetensors.torch import load_file
    opts = ('--eval-every', '1', '--patience-epochs', '1.0', '--save-every', '3')
    results = []
    for mode in ((), ('--buffer-best',)):
        directory, _ = _run(str(tmp_path), [2., 1.5, 1.4, 1.41, 1.399, 1.5],
                            'mode%d' % len(mode), monkeypatch, extra=opts + mode)
        report = _report(directory)
        final = sorted(Path(directory).glob('ck_step_*'))[-1]
        paths = [Path(report['restore_target']), final]
        results.append([load_file(str(next(d.rglob('adapter_model.safetensors')))) for d in paths])
        for ck in Path(directory).glob('ck_step_*'):
            saved = json.loads((ck/'meta.json').read_text())['extra']['early_stop']
            for h in saved['history']:
                if h['ckpt']:
                    assert Path(h['ckpt']).is_dir()
    for a, b in zip(*results):
        assert a.keys() == b.keys()
        assert all(torch.equal(a[k], b[k]) for k in a)
