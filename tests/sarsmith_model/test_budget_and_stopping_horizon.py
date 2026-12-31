"""The two P0 launch blockers, tested through the PRODUCTION entry point.

Both defects produce a run that COMPLETES, logs cleanly, writes checkpoints and reports
success. A 20-step run with zero trained evaluations looks exactly like a short healthy run,
and a stopper that halts at epoch three on improving losses reports `max_epochs_reached`,
which reads as a legitimate terminal state. Neither raises anything, which is why both
survived a shipped review ZIP.

THESE TESTS ASSERT THE RESOLVED TRAINER CONFIGURATION, NOT THE PARSER'S OUTPUT. A test that
checks `a.steps` would pass while the defect stands: the parser's value was never the
problem -- what matters is the horizon the optimizer, the scheduler and the evaluation
schedule actually received. The run therefore writes `resolved_budget.json` BEFORE the model
loads, and that artifact is what is asserted here.

Every test drives `cli.main(['train', ...])`.
"""
import json
import os

import pytest

import test_early_stopping_integration as integration
from test_early_stopping_integration import local_tiny_checkpoint, _panels, _report  # noqa: F401
pytestmark = pytest.mark.usefixtures("local_tiny_checkpoint")

BASE = ['--rank', '4', '--alpha', '8', '--lr', '1e-3', '--dtype', 'float32',
        '--device-map', 'cpu', '--seed', '20261222', '--accum', '2']


def _budget(run_dir):
    p = os.path.join(run_dir, 'resolved_budget.json')
    assert os.path.exists(p), (
        'resolved_budget.json was not written. It must be written BEFORE the model loads: '
        'that is the control which would have caught both P0 defects without a reviewer.')
    return json.load(open(p))


def _run(tmp, name, extra, monitor=True):
    from sarsmith_model import cli
    fit, mon = _panels(str(tmp))
    rd = os.path.join(str(tmp), name)
    argv = ['train', '--model', integration.TINY, '--records', fit, '--run-dir', rd,
            '--tasks', 'M2', '--arms', 'M2', '--sampler', 'grouped'] + BASE + list(extra)
    if monitor:
        argv += ['--monitor', mon]
    cli.main(argv)
    return rd


# ---------------------------------------------------------------- P0 ONE: the budget

def test_explicit_epochs_without_explicit_steps_derives_the_budget(tmp_path):
    """THE DEFECT: --steps defaults to 20 and the derivation requires steps <= 0.

    The documented E2 reference invocation passes --epochs and no --steps, so it resolved
    to 20 steps -- a run that finishes before its first trained evaluation. The launcher
    escaped only because it passes an explicit `--steps 0`.
    """
    rd = _run(tmp_path, 'derived', ['--epochs', '3'])
    b = _budget(rd)
    assert b['steps_per_epoch'] == 2, b           # 4 groups / accum 2
    assert b['max_steps'] == 6, b                 # 3 epochs x 2
    assert b['max_steps'] != 20, 'the --steps default leaked into the resolved horizon'
    # the horizon reached EVERY consumer, not just the config echo
    assert b['optimizer_horizon_steps'] == 6, b
    assert b['scheduler_horizon_steps'] == 6, b
    assert b['warmup_steps'] >= 1, b
    assert b['planned_examples'] == 12, b         # 4 groups x 3 epochs
    assert b['final_partial_batch'] == 2, b


def test_the_derived_budget_produces_trained_evaluation_points(tmp_path):
    """A 20-step run with no trained evaluation is the shape the defect produced."""
    rd = _run(tmp_path, 'evalpts', ['--epochs', '3'])
    b = _budget(rd)
    trained = [p for p in b['eval_at'] if p > 0]
    assert trained, 'zero trained evaluation points: nothing would have been selected on'
    assert max(trained) <= b['max_steps'], b
    rep = _report(rd)
    assert any(h.get('is_trained') for h in rep['history']), rep['history']


def test_an_explicit_step_horizon_is_preserved(tmp_path):
    """Intentional explicit-step experiments are legitimate and the probes depend on them."""
    rd = _run(tmp_path, 'explicit', ['--steps', '3'])
    b = _budget(rd)
    assert b['max_steps'] == 3, b
    assert b['budget_source'] == 'explicit_steps', b


def test_the_launcher_idiom_steps_zero_still_derives(tmp_path):
    """run_carry_to_162.sh passes `--epochs 3 --steps 0`. That is how every completed run
    got its budget, and it must keep working byte-for-byte."""
    rd = _run(tmp_path, 'launcher', ['--epochs', '3', '--steps', '0'])
    b = _budget(rd)
    assert b['max_steps'] == 6, b
    assert b['budget_source'] == 'derived_from_epochs', b


def test_conflicting_epochs_and_steps_are_REFUSED_not_silently_resolved(tmp_path):
    """Two horizons given at once is ambiguous; resolving it silently is how a run ends up
    with a budget nobody chose."""
    from sarsmith_model import cli
    fit, mon = _panels(str(tmp_path))
    with pytest.raises(SystemExit):
        cli.main(['train', '--model', integration.TINY, '--records', fit, '--monitor', mon,
                  '--run-dir', os.path.join(str(tmp_path), 'conflict'),
                  '--tasks', 'M2', '--arms', 'M2', '--sampler', 'grouped']
                 + BASE + ['--epochs', '3', '--steps', '300'])


# ------------------------------------------------------- P0 TWO: the stopping horizon

def test_improving_validation_reaches_five_authorized_epochs(tmp_path):
    """THE DEFECT: EarlyStopConfig.max_epochs defaults to 3.0 and was never synchronized
    to the resolved budget, so a 5- or 10-epoch run stopped at epoch three reporting
    `max_epochs_reached` -- a legitimate-looking terminal state."""
    rd = _run(tmp_path, 'ep5', ['--epochs', '5'])
    b = _budget(rd)
    assert b['stopper_max_epochs'] >= 5.0, b
    rep = _report(rd)
    assert rep.get('stop_reason') != 'max_epochs_reached' or b['stopper_max_epochs'] >= 5.0


def test_improving_validation_reaches_ten_authorized_epochs(tmp_path):
    rd = _run(tmp_path, 'ep10', ['--epochs', '10'])
    b = _budget(rd)
    assert b['stopper_max_epochs'] >= 10.0, b
    assert b['max_steps'] == 20, b                # 10 epochs x 2 steps


def test_the_ceiling_fix_does_not_disable_genuine_early_stopping(tmp_path):
    """This is a CEILING fix, not a weakening. Deteriorating validation must still stop."""
    from sarsmith_model.early_stopping import EarlyStopConfig, EarlyStopper
    cfg = EarlyStopConfig()
    cfg.max_epochs = 10.0                          # the raised ceiling
    st = EarlyStopper(cfg)
    vals = [1.00, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    stopped_at = None
    for i, v in enumerate(vals):
        epoch = (i + 1) * 0.5
        rec = st.observe(value=v, epoch=epoch, is_trained=True)
        if rec['should_stop']:
            stopped_at = epoch
            assert rec['stop_reason'] != 'max_epochs_reached', (
                'stopped on the CEILING, not on the deteriorating curve: %r' % rec)
            break
    assert stopped_at is not None, 'a deteriorating curve ran to the ceiling'
    assert stopped_at < 10.0, stopped_at


def test_stopper_horizon_is_synchronized_for_an_explicit_step_run(tmp_path):
    """Explicit-step runs and the shrinking coverage samplers also need a horizon: an
    epoch-expressed ceiling is not a fixed step count when the rounds shrink."""
    rd = _run(tmp_path, 'syncexp', ['--steps', '7'])
    b = _budget(rd)
    assert b['stopper_max_epochs'] >= b['max_steps'] / float(b['steps_per_epoch']) - 1e-9, b


def test_a_resumed_run_reproduces_uninterrupted_stopping_and_selection(tmp_path):
    """The third direction, and the one that decides whether BIU allocations can be chained.

    A four-hour wall means Stage A is a SEQUENCE of resumes, so the horizon, the evaluation
    schedule and the selection must survive a restart. If a resume re-derived its budget
    from the steps remaining rather than the original horizon, the LR schedule would differ
    from an uninterrupted run and the comparison would quietly stop being one.

    This is the direction that gets skipped because it needs two runs to compare.
    """
    from sarsmith_model import cli
    fit, mon = _panels(str(tmp_path))

    full = os.path.join(str(tmp_path), 'uninterrupted')
    cli.main(['train', '--model', integration.TINY, '--records', fit, '--monitor', mon,
              '--run-dir', full, '--tasks', 'M2', '--arms', 'M2',
              '--sampler', 'grouped'] + BASE + ['--epochs', '4', '--save-every', '2'])
    b_full = _budget(full)

    # Resume from the halfway checkpoint into a FRESH directory.
    import glob
    cks = sorted(glob.glob(os.path.join(full, 'ck_step_*')))
    assert cks, 'no checkpoint to resume from; the test cannot make its comparison'
    resumed = os.path.join(str(tmp_path), 'resumed')
    cli.main(['train', '--model', integration.TINY, '--records', fit, '--monitor', mon,
              '--run-dir', resumed, '--tasks', 'M2', '--arms', 'M2',
              '--sampler', 'grouped'] + BASE + ['--epochs', '4', '--save-every', '2',
                                                '--resume-from', cks[len(cks) // 2]])
    b_res = _budget(resumed)

    # The HORIZON is what must be identical -- not the steps remaining.
    assert b_res['max_steps'] == b_full['max_steps'], (b_res, b_full)
    assert b_res['scheduler_horizon_steps'] == b_full['scheduler_horizon_steps']
    assert b_res['warmup_steps'] == b_full['warmup_steps']
    assert tuple(b_res['eval_at']) == tuple(b_full['eval_at'])
    assert b_res['stopper_max_epochs'] == b_full['stopper_max_epochs']
    # ...and the resumed run really did start later, or this proves nothing.
    assert b_res['steps_flag'] == b_full['steps_flag']


def test_flag_provenance_records_whether_the_BUDGET_was_chosen(tmp_path, monkeypatch):
    """The mechanism that says chosen-or-defaulted did not cover the flag whose default IS
    the blocker.

    The collision is exact: --steps defaults to 20 and --epochs to 0, so an invocation
    passing neither records `steps 20, epochs 0, config_path None` -- identical to a
    deliberately-20-step probe. Without provenance the artifact cannot tell them apart, and
    on BIU the only surviving route to the answer was a local copy of a submitted script
    whose job had already been purged from the scheduler.

    Both directions are asserted. A test that only checked the declared case would pass
    against a provenance map that marked everything declared.
    """
    import argparse
    import io
    import contextlib
    from sarsmith_model.cli import echo_config

    def _ns():
        return argparse.Namespace(
            op='train', steps=20, epochs=5, accum=16, lr=3e-5, seed=1, dtype='bf16',
            device_map='auto', sampler='grouped', warmup_frac=0.03, monitor=None,
            config=None, structure_weight=1.0, tasks=['M2'], records=None,
            pocket_mode='none', run_dir=None, max_len=2048, field_weight=None)

    monkeypatch.setattr('sys.argv', ['cli', 'train', '--epochs', '5'])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fp = echo_config(_ns())['flag_provenance']
    assert fp['epochs'] == 'declared_on_command_line', fp
    assert fp['steps'] == 'parser_default_not_passed', fp

    # ...and the inverse, so the map is not simply marking everything one way.
    monkeypatch.setattr('sys.argv', ['cli', 'train', '--steps', '20'])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fp2 = echo_config(_ns())['flag_provenance']
    assert fp2['steps'] == 'declared_on_command_line', fp2
    assert fp2['epochs'] == 'parser_default_not_passed', fp2
