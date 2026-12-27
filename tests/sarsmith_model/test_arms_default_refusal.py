"""--arms must not arrive by omission when the default would COST rows.

The default is all four production arms, and shared_episodes keeps a row only if EVERY arm in that
set can train on it -- which requires a product AND a strategy. On the reasoning-complete core
panel that removes nothing, which is why every production and LoRA arm was unaffected. On a panel
carrying partially-supervised rows it removed 11,601 of 18,945 and two thirds of the hypothesis
pool, and the arm trained a third of its experiment under the full one's name.

The guard is a REFUSAL rather than a changed default, and it is DATA-DEPENDENT: it fires only when
the default would actually drop rows. That is what keeps every completed run byte-reproducible --
those runs lost nothing to the default, so a guard that fires only on loss cannot reach them.

Both directions are tested, because a guard that refused every omission would also pass a
refusal-only test while breaking every existing invocation.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

import argparse  # noqa: E402

from sarsmith_model.cli import resolve_training_selection  # noqa: E402

COMPLETE = {'parent_smiles': 'CCO', 'objective': 'potency', 'hypothesis': 'add methyl',
            'strategy': 'append C3', 'product': 'CCCO', 'paper_id': 'doc_1',
            'episode_uid': 'e1', 'engine': 't'}


def _panel(tmp_path, n_complete, n_hyp_only):
    rows = []
    for i in range(n_complete):
        rows.append(dict(COMPLETE, pair_uid='c%d' % i, episode_uid='ec%d' % i))
    for i in range(n_hyp_only):
        r = dict(COMPLETE, pair_uid='h%d' % i, episode_uid='eh%d' % i)
        r['strategy'] = None
        r['product'] = None
        rows.append(r)
    p = tmp_path / 'panel.jsonl'
    with open(p, 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')
    return str(p)


def _args(panel, tasks, arms=None):
    return argparse.Namespace(records=panel, tasks=tasks, arms=arms, seed=1,
                              max_episodes=0, exclude_disconnected=False)


def test_refuses_when_the_default_would_drop_rows(tmp_path):
    """The M5-H case: a hypothesis-only task on a panel carrying partial rows."""
    panel = _panel(tmp_path, n_complete=4, n_hyp_only=6)
    with pytest.raises(SystemExit) as e:
        resolve_training_selection(_args(panel, ['P-H']))
    msg = str(e.value)
    assert '--arms was not given' in msg
    assert 'drops 6 of 10 rows' in msg          # the actual cost, in the message


def test_accepts_the_omission_when_the_default_costs_NOTHING(tmp_path):
    """NON-VACUITY. The reasoning-complete panel: every completed arm's situation.

    Without this, a guard refusing every omission would pass the test above while breaking
    every production invocation, all of which omit --arms.
    """
    panel = _panel(tmp_path, n_complete=10, n_hyp_only=0)
    recs, eligible, conn, arms = resolve_training_selection(_args(panel, ['P-H']))
    assert len(recs) == 10
    assert list(arms) == ['M1', 'M2', 'M3-R', 'M3-M']   # default still applies, unchanged


def test_explicit_arms_is_never_refused(tmp_path):
    """The escape is to STATE the arms, which is the whole point of the refusal."""
    panel = _panel(tmp_path, n_complete=4, n_hyp_only=6)
    recs, eligible, conn, arms = resolve_training_selection(
        _args(panel, ['P-H'], arms=['P-H']))
    assert list(arms) == ['P-H']
    assert len(eligible) == 10                   # all rows reachable, nothing stripped


def test_a_complete_task_on_a_mixed_panel_is_not_refused(tmp_path):
    """M2 needs all five fields, so the default costs it nothing even on a mixed panel."""
    panel = _panel(tmp_path, n_complete=4, n_hyp_only=6)
    recs, eligible, conn, arms = resolve_training_selection(_args(panel, ['M2']))
    assert len(eligible) == 4                    # the partial rows are correctly absent
