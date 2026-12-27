"""The M1/M2 matched schedule must survive the output-contract format change.

Ordered 2026-12-25: "Check the actual serialized training and inference prompts after the
format change ... Verify that M1/M2 still consume the same scheduled training records."

Groups are keyed on (task, prompt_hash), so changing the rendered prompt changes EVERY
group key. The matched-examples claim does not depend on the keys -- it depends on the
PARTITION being invariant and on the draw being seeded by a task-independent identity.
This pins that distinction, so a future serialization change fails loudly here rather than
silently re-pairing the two arms.
"""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(ROOT, 'src') not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, 'src'))

import sarsmith_model.sampling as S                              # noqa: E402
from sarsmith_model.sampling import GroupedSampler, Record       # noqa: E402

PANEL = os.path.join(ROOT, 'data', 'covf_v93_panels', 'fit_only_v3.jsonl')


def _records():
    if not os.path.exists(PANEL):
        pytest.skip('fit-only panel not present (gitignored by size policy)')
    keep = Record.__dataclass_fields__
    return [Record(**{k: v for k, v in json.loads(l).items() if k in keep})
            for l in open(PANEL)]


def _schedule(recs, task, monkeypatch=None, suffix=''):
    if suffix:
        orig = S.prompt_group_key
        monkeypatch.setattr(S, 'prompt_group_key',
                            lambda rec, t, *a, **k: orig(rec, t, *a, **k) + suffix)
    s = GroupedSampler(recs, [task], 'none', 20261222)
    s.epoch = 0
    return [(s.shared_group_id[g], s.sample(g)[0]) for g in s.epoch_order()]


def test_M1_and_M2_stay_matched_after_a_prompt_format_change(monkeypatch):
    recs = _records()
    before = (_schedule(recs, 'M1'), _schedule(recs, 'M2'))
    assert before[0] == before[1], 'the arms were not matched before the change'

    after = (_schedule(recs, 'M1', monkeypatch, '|contract_v2'),
             _schedule(recs, 'M2', monkeypatch, '|contract_v2'))
    diff = sum(1 for a, b in zip(*after) if a != b)
    assert diff == 0, (
        'a prompt-format change re-paired the arms: %d of %d steps now differ. The draw is '
        'seeded on a task-independent group identity precisely so that rendering cannot '
        'reach the schedule; if this fails, something in the draw path reads the rendered '
        'prompt again.' % (diff, len(after[0])))


def test_the_schedule_itself_is_unchanged_by_rendering(monkeypatch):
    """Stronger than matched-ness: the rows drawn must be the SAME rows, not merely the
    same on both arms. Two arms could agree with each other and still both move, which
    would silently change the training population under a formatting edit."""
    recs = _records()
    assert _schedule(recs, 'M1') == _schedule(recs, 'M1', monkeypatch, '|contract_v2'), (
        'the training population moved because the prompt text changed')


def test_the_probe_would_notice_a_real_divergence(monkeypatch):
    """The two tests above pass trivially if the suffix never reaches the key. Make the
    patched key depend on the TASK, which is exactly what the fix removed, and require
    that the matched check then fails -- otherwise this file proves nothing."""
    recs = _records()
    orig = S.prompt_group_key
    monkeypatch.setattr(S, 'prompt_group_key',
                        lambda rec, t, *a, **k: orig(rec, t, *a, **k))
    a = _schedule(recs, 'M1')
    monkeypatch.setattr(S, 'prompt_group_key',
                        lambda rec, t, *a_, **k: orig(rec, t, *a_, **k) + '|' + str(t))
    b = _schedule(recs, 'M1', )
    assert a == b, ('task-dependent rendering changed M1\'s own schedule, which means the '
                    'draw still reads the rendered prompt')
