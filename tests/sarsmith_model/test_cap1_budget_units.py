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


def test_cap_budgets_before_grouped_and_distinct_parents():
    from sarsmith_model.cli import _resolve_budget
    from sarsmith_model.trainer import epoch_stream, TrainConfig
    records = _recs(10, 3)
    records += records[:10] * 3
    for cap in (1, 2):
        name = 'reasoning_cap%d' % cap
        cfg = TrainConfig(task='P-H', sampler=name)
        args = argparse.Namespace(sampler=name, seed=cfg.seed, epochs=5, steps=0,
                                  accum=16, eval_every=10, warmup_frac=.03)
        budget = _resolve_budget(args, records, 'P-H', object())
        assert budget['per_epoch_units'] == 10 * cap
        assert budget['max_steps'] == 5 * cap
        assert budget['per_epoch_unit_name'] == ('distinct_reasoning_texts' if cap == 1
                                                 else 'distinct_text_parent_draws_cap2')
        seen = {}
        for epoch in range(3):
            seq = epoch_stream(records, cfg, epoch)
            assert len(seq) == cap * 10
            assert len({records[i].hypothesis for i, _ in seq[:10]}) == 10
            for i, _ in seq:
                r = records[i]
                seen.setdefault(r.hypothesis, []).append(r.parent_smiles)
        assert all(len(set(v[:3])) == 3 for v in seen.values())


def test_epoch_patience_survives_resume():
    import json
    from sarsmith_model.early_stopping import EarlyStopConfig, EarlyStopper
    a = EarlyStopper(EarlyStopConfig(patience_epochs=1., max_epochs=5))
    a.observe(1., 1.25)
    b = EarlyStopper(EarlyStopConfig())
    b.load_state_dict(json.loads(json.dumps(a.state_dict())))
    for epoch in (1.4, 1.6, 2., 2.25):
        assert a.observe(1.2, epoch) == b.observe(1.2, epoch)
        assert a.state_dict() == b.state_dict()
        assert bool(b.stopped_reason) == (epoch == 2.25)
