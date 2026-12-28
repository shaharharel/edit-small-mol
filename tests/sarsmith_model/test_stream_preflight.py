"""The stream preflight must REFUSE a stream that cannot be drawn, and ACCEPT one that can.

cap-1 died at step 0 after loading a 28 GB backbone because the training loop's row-index
allow-list omitted it and called .sample() on None. The capability had to be present in FOUR
places -- deployed tree, launcher, budget resolver, and the loop's dispatch -- and three said yes.
Each fix made the next layer reachable, so the failure moved OUTWARD rather than recurring.

The dispatch is now keyed on the invariant rather than an allow-list: only `grouped` yields group
keys needing a draw, so a new row-index sampler needs no change there. These tests pin that.
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from sarsmith_model.tasks import Record                                  # noqa: E402
from sarsmith_model.trainer import TrainConfig, epoch_stream             # noqa: E402


def _recs(n=8):
    return [Record(parent_smiles='P%d' % i, objective='o', hypothesis='hyp %d' % (i % 3),
                   strategy='s', product='CCO', paper_id='doc_1', pair_uid='u%d' % i,
                   episode_uid='e%d' % i, engine='t', meta={}) for i in range(n)]


@pytest.mark.parametrize('mode', ['reasoning_cap1', 'row_uniform', 'product_coverage',
                                  'global_product_dedup'])
def test_non_grouped_modes_yield_row_index_tuples_and_need_no_sampler(mode):
    """The invariant the dispatch is now keyed on."""
    cfg = TrainConfig(task='P-H', adapter_name='P-H', sampler=mode, seed=1)
    stream = epoch_stream(_recs(), cfg, 0, None)      # sampler=None, as op_train passes
    assert stream, 'mode %r produced an EMPTY epoch' % mode
    item = stream[0]
    assert isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], int), (
        'mode %r yielded %r, not the (row_index, task) tuple the loop consumes' % (mode, item))


def test_the_dispatch_is_keyed_on_grouped_not_on_an_allow_list():
    """SOURCE assertion. An allow-list is what omitted cap-1; the invariant cannot omit a mode."""
    # CODE LINES ONLY. Both of these assertions first failed on strings in COMMENTS -- the old
    # allow-list is quoted in the comment explaining why it was replaced, and the comment about a
    # broad `except` contains that phrase. A count cannot tell a command from the comment about it,
    # which this project records, and it bit inside the test written to pin the fix.
    lines = [l for l in open(os.path.join(os.path.dirname(__file__), '..', '..', 'src',
                                          'sarsmith_model', 'trainer.py'))
             if not l.lstrip().startswith('#')]
    code = ''.join(lines)
    assert "if cfg.sampler != 'grouped':" in code, (
        'the row-index dispatch must key on != grouped; an allow-list silently omits new samplers')
    assert "if cfg.sampler in ('row_uniform', 'product_coverage'," not in code, (
        'the allow-list that omitted reasoning_cap1 is back in the CODE')


def test_the_preflight_runs_before_the_backbone_loads():
    """ORDERING in op_train: the probe must precede build_arm or it costs a 28 GB load."""
    src = open(os.path.join(os.path.dirname(__file__), '..', '..', 'src',
                            'sarsmith_model', 'cli.py')).read()
    i_pre = src.find('STREAM PREFLIGHT, IMMEDIATELY BEFORE THE BACKBONE LOADS')
    assert i_pre != -1, 'the stream preflight is absent'
    i_load = src.find('backbone.build_arm(a.model, adapters=(task,)', i_pre)
    assert i_load > i_pre, 'the preflight must come BEFORE build_arm'


def test_the_preflight_catch_is_narrow():
    """A broad `except Exception` disguised a NameError in my own first version as a stream
    refusal, and 23 training tests failed with a message about samplers."""
    src = open(os.path.join(os.path.dirname(__file__), '..', '..', 'src',
                            'sarsmith_model', 'cli.py')).read()
    lines = [l for l in src.splitlines() if not l.lstrip().startswith('#')]
    i = next(n for n, l in enumerate(lines) if '_epoch_stream(eligible, _pcfg, 0, sampler)' in l)
    window = '\n'.join(lines[i:i + 30])
    assert 'except Exception' not in window, (
        'a broad catch here lets a defect in the guard masquerade as the condition it checks')
    assert 'except (' in window, 'the preflight must catch a NARROW set, not nothing at all'
