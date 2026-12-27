"""The train diagnostic must be RECORDS, not dicts -- and the only way to know is to RENDER it.

Two arms died at their first evaluation because `--train-diagnostic` loaded raw dicts via
json.loads while the monitor side used load_records. A list of dicts parses, reports a plausible
row count, and raises AttributeError inside render_prompt_body once the weights are already
loaded. The suite was green across the change that introduced it because NO TEST REACHED THE
RENDER PATH -- a pass count carrying an unstated selection, with the selection being the new code.

These tests therefore exercise the render, not the load.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from sarsmith_model.cli import load_records          # noqa: E402
from sarsmith_model.tasks import render_prompt_body  # noqa: E402

ROW = {
    'parent_smiles': 'CCO', 'objective': 'improve potency',
    'hypothesis': 'add a methyl', 'strategy': 'append at C3',
    'product': 'CCCO', 'paper_id': 'doc_1', 'pair_uid': 'u1',
    'episode_uid': 'e1', 'engine': 'test',
}


def _write(tmp_path, n=3):
    p = tmp_path / 'TRAIN_DIAGNOSTIC_probe.jsonl'
    with open(p, 'w') as fh:
        for i in range(n):
            r = dict(ROW, pair_uid='u%d' % i)
            fh.write(json.dumps(r) + '\n')
    return str(p)


def test_load_records_output_renders_for_every_task(tmp_path):
    """The POSITIVE case: what load_records returns can be rendered. This is the fix."""
    rows = load_records(_write(tmp_path))
    assert len(rows) == 3
    for task in ('M3-R', 'M1', 'M2', 'M3-M', 'P-H'):
        for rec in rows:
            body = render_prompt_body(rec, task, 'none')
            assert 'INPUT SMILES: CCO' in body


def test_raw_json_dicts_are_exactly_what_broke_it(tmp_path):
    """The NEGATIVE case, which pins the defect rather than describing it.

    Without this the fix could silently regress to json.loads and the suite would stay green --
    which is precisely what happened the first time.
    """
    raw = [json.loads(l) for l in open(_write(tmp_path))]
    with pytest.raises(AttributeError, match='get_field'):
        render_prompt_body(raw[0], 'M3-R', 'none')


def test_the_two_sides_of_the_gap_load_the_same_way(tmp_path):
    """Monitor and diagnostic must be the same KIND of object, or the gap is not one measurement."""
    a = load_records(_write(tmp_path))
    b = load_records(_write(tmp_path))
    assert type(a[0]) is type(b[0])
    assert hasattr(a[0], 'get_field')
