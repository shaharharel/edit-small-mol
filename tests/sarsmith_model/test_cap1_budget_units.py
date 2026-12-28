"""cap-1's epoch must be sized by its OWN unit, not by rows and not by prompt groups.

A cap-1 run resolved 1,185 steps/epoch against its actual 187 -- max_steps 5,925 instead of 935, a
6.3x budget on the one arm whose purpose is controlling exposure. The STREAM was cap-1 and the
SCHEDULE was row-uniform's: a correct sampler with someone else's budget, which is worse than a
wrong sampler because every log line looks right.

The ordering assertion is the load-bearing one: a GroupedSampler is constructed regardless of
cfg.sampler, so the prompt-group branch shadows every later case whenever that object exists.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from sarsmith_model.tasks import Record                    # noqa: E402
from sarsmith_model.trainer import reasoning_cap1_order    # noqa: E402


def _recs(n_texts, rows_per_text):
    out = []
    for t in range(n_texts):
        for r in range(rows_per_text):
            out.append(Record(parent_smiles='P%d_%d' % (t, r), objective='o',
                              hypothesis='hyp %d' % t, strategy='s', product='CCO',
                              paper_id='doc_1', pair_uid='u%d_%d' % (t, r),
                              episode_uid='e', engine='t', meta={}))
    return out


def test_cap1_epoch_is_the_distinct_text_count_not_the_row_count():
    recs = _recs(n_texts=40, rows_per_text=5)        # 200 rows, 40 texts
    units = len(reasoning_cap1_order(recs, 'P-H', seed=1, epoch=0))
    assert units == 40, 'cap-1 unit must be the distinct text, got %d' % units
    assert units != len(recs), 'sizing by rows is the defect this test pins'
    assert math.ceil(units / 16) == 3


def test_the_cap1_branch_precedes_the_grouped_branch_in_the_source():
    """ORDERING. A GroupedSampler exists regardless, so a later branch is unreachable."""
    src = open(os.path.join(os.path.dirname(__file__), '..', '..', 'src',
                            'sarsmith_model', 'cli.py')).read()
    i_cap1 = src.find("if a.sampler == 'reasoning_cap1':")
    i_grouped = src.find('elif sampler is not None:')
    assert i_cap1 != -1, 'the cap-1 budget branch is absent'
    assert i_grouped != -1
    assert i_cap1 < i_grouped, (
        'the cap-1 branch must be tested BEFORE `sampler is not None`, or a constructed '
        'GroupedSampler shadows it and the budget silently becomes prompt_groups')


def test_the_unit_name_says_which_unit_was_used():
    """The artifact must name the unit, or 187 and 343 are indistinguishable in a log."""
    src = open(os.path.join(os.path.dirname(__file__), '..', '..', 'src',
                            'sarsmith_model', 'cli.py')).read()
    assert 'distinct_reasoning_texts' in src
