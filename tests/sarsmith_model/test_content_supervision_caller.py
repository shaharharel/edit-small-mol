"""`content_supervision_survives` must have a CALLER, and it must be shown to fire.

IT WAS TESTED AND UNWIRED FOR HOURS. The function existed with four unit tests and its own
docstring saying "The caller SKIPS these rather than presenting them" -- and there was no
caller anywhere in src/, experiments/ or scripts/. That is the documented-constraint-with-no-
mechanism pattern for the fourth time in this project, after the peptide rule that ran
callerless for weeks.

WHAT IT PREVENTS, concretely: on a reasoning-only task the supervised spans are
('hypothesis','strategy'), so a fully-capped row keeps non-zero weight only on `_structure`.
That step teaches tag shape while being counted as a reasoning exposure -- corrupting the
gradient and the exposure accounting at once, and producing a clean log of the wrong
experiment.

These tests run the REAL training path on a tiny CPU model, because the defect lives in the
loop rather than in the predicate, and a unit test of the predicate is what we already had.
"""
import json
import os

import pytest

import test_early_stopping_integration as integration
from test_early_stopping_integration import local_tiny_checkpoint  # noqa: F401
pytestmark = pytest.mark.usefixtures("local_tiny_checkpoint")


def _repeated_hypothesis_panel(tmp, n=8, kind='fit'):
    """Every row carries the SAME normalized hypothesis text, so a cap of 1 bites from row 2."""
    rows = [{'paper_id': '%s_p%d' % (kind, i), 'pair_uid': '%s_u%d' % (kind, i),
             'episode_uid': '%s_e%d' % (kind, i), 'plan_id': '%s_pl%d' % (kind, i),
             'parent_smiles': 'C' * (i + 1) + 'O',
             'objective': 'improve potency at site %d' % i,
             # IDENTICAL text across rows, differing only in case and whitespace, which the
             # text key normalizes away -- that is the point: the pair key would see these as
             # four distinct first presentations.
             # HALF the rows share one normalized text (differing only in case and
             # whitespace, which the text key normalizes away, where the PAIR key would see
             # four distinct first presentations); the other half are unique, so the cap bites
             # on some rows while a step can still be assembled.
             'hypothesis': ('  Adding A Group Helps  ' if i % 2 else 'adding a group helps')
                           if i < n // 2 else 'unique hypothesis %d' % i,
             'strategy': ('  Append A Methyl  ' if i % 2 else 'append a methyl')
                         if i < n // 2 else 'unique strategy %d' % i,
             'product': 'C' * (i + 1) + 'CO',
             'partition': kind, 'engine': 'test'} for i in range(n)]
    fit = os.path.join(tmp, 'rep_%s.jsonl' % kind)
    with open(fit, 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')
    return fit


def _excluded(run_dir):
    p = os.path.join(run_dir, 'excluded_examples.jsonl')
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p)]


def _argv(fit, mon, run_dir, *extra):
    return ['train', '--model', integration.TINY, '--records', fit, '--monitor', mon,
            '--run-dir', str(run_dir), '--tasks', 'M3-R', '--arms', 'M3-R',
            '--sampler', 'grouped', '--accum', '2', '--epochs', '1', '--steps', '0',
            '--rank', '4', '--alpha', '8', '--lr', '1e-3', '--dtype', 'float32',
            '--device-map', 'cpu', '--seed', '20261222'] + list(extra)


def test_a_capped_reasoning_only_row_is_SKIPPED_not_presented(tmp_path):
    """THE FIRING CASE. With cap 1 on M3-R, rows past the first exposure of a text keep weight
    only on `_structure`, and the loop must skip them rather than take a formatting-only step.

    THE RUN MAY ABORT, AND THAT IS CORRECT RATHER THAN TOLERATED. A text cap is PERMANENT:
    once a normalized text is at cap, every later row carrying it is also at cap, so on a
    reasoning-only task the presentable population SHRINKS epoch over epoch. When nothing
    content-bearing can be assembled the alternative to aborting is a step that teaches tag
    shape while being counted as a reasoning exposure -- the clean-log-of-the-wrong-experiment
    case this guard exists to prevent. The test accepts either outcome and asserts on the
    EVIDENCE, because both outcomes mean the guard fired.
    """
    from sarsmith_model import cli
    fit = _repeated_hypothesis_panel(str(tmp_path), n=12)
    mon = _repeated_hypothesis_panel(str(tmp_path), n=2, kind='monitor')
    rd = os.path.join(str(tmp_path), 'capped')
    aborted = None
    try:
        cli.main(_argv(fit, mon, rd,
                       '--reasoning-repetition-mode', 'text_cap',
                       '--reasoning-text-cap', '1'))
    except RuntimeError as err:
        aborted = str(err)

    reasons = [e.get('reason') for e in _excluded(rd)]
    assert any(r == 'no_content_supervision_survives_repetition_cap' for r in reasons), (
        'the cap left no content supervision on at least one row and the loop presented it '
        'anyway -- reasons seen: %r' % (reasons,))

    if aborted is not None:
        # THE MESSAGE MUST NAME THE CAP, NOT THE TOKENIZER. A row skipped by this guard
        # ENCODED FINE; reporting it as "unencodable" sends the next reader after a tokenizer
        # problem that does not exist, which is the lying-instrument shape in an error string.
        assert 'repetition cap' in aborted and 'encoded fine' in aborted, aborted
        assert 'consecutive examples were unencodable' not in aborted, aborted


def test_an_UNCAPPED_run_skips_NOTHING_for_this_reason(tmp_path):
    """THE NON-VACUITY HALF. Without the cap no row can lose its content supervision, so the
    skip must never fire -- otherwise a guard that dropped every example would pass the test
    above while silently emptying a reference run.
    """
    from sarsmith_model import cli
    fit = _repeated_hypothesis_panel(str(tmp_path), n=12)
    mon = _repeated_hypothesis_panel(str(tmp_path), n=2, kind='monitor')
    rd = os.path.join(str(tmp_path), 'uncapped')
    cli.main(_argv(fit, mon, rd))
    reasons = [e.get('reason') for e in _excluded(rd)]
    assert not any(r == 'no_content_supervision_survives_repetition_cap' for r in reasons), (
        'an uncapped reference run skipped a row for losing content supervision, which cannot '
        'happen -- reasons seen: %r' % (reasons,))
