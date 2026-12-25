"""M1 and M2 must consume identical ordered examples ACROSS A RESUME, not only in a
fresh run.

Ordered 2026-12-25: "Verify identical ordered training examples at matched steps,
including resume." The matched-step tests in test_shared_schedule.py build each sampler
once and walk it to the end, which never exercises state_dict/load_state_dict. A resume
reconstructs the sampler from a checkpoint and replays a cursor, so it is a second,
independent way for the two arms to come apart -- and the one that fires in production,
where a preempted spot VM resumes mid-epoch.
"""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(ROOT, 'src') not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, 'src'))

from sarsmith_model.sampling import GroupedSampler, Record   # noqa: E402

PANEL = os.path.join(ROOT, 'data', 'covf_v93_panels', 'matched_core_train_v3.jsonl')


def _records():
    if not os.path.exists(PANEL):
        pytest.skip('canonical panel not present (gitignored by size policy)')
    rows = [json.loads(l) for l in open(PANEL)]
    keep = Record.__dataclass_fields__
    return [Record(**{k: v for k, v in r.items() if k in keep}) for r in rows]


def _sampler(recs, task):
    return GroupedSampler(recs, [task], 'none', 20261222)


def _walk(s, n=None):
    order = s.epoch_order()
    if n is not None:
        order = order[:n]
    return [s.sample(g) for g in order], order


def test_resume_midepoch_keeps_M1_and_M2_on_identical_rows():
    recs = _records()
    a, b = _sampler(recs, 'M1'), _sampler(recs, 'M2')
    order_a, order_b = a.epoch_order(), b.epoch_order()
    # NOT order_a == order_b: group keys are (task, prompt_hash), so they differ by
    # namespace even when the two arms walk the same groups in the same order. Comparing
    # the keys reports a divergence that is not there -- the same NOT_COMPARABLE mistake
    # train-owner and I each made today, in the code written to detect it. The
    # task-independent identity is what must align.
    assert [a.shared_group_id[g] for g in order_a] == [b.shared_group_id[g] for g in order_b], \
        'group order already diverges before any resume'

    cut = len(order_a) // 3
    for g in order_a[:cut]:
        a.sample(g)
    for g in order_b[:cut]:
        b.sample(g)

    # Round-trip through JSON, as a real checkpoint does.
    a2, b2 = _sampler(recs, 'M1'), _sampler(recs, 'M2')
    a2.load_state_dict(json.loads(json.dumps(a.state_dict())))
    b2.load_state_dict(json.loads(json.dumps(b.state_dict())))

    rows_a = [a2.sample(g)[0] for g in order_a[cut:]]
    rows_b = [b2.sample(g)[0] for g in order_b[cut:]]
    assert rows_a == rows_b, (
        'M1 and M2 drew different rows after resuming from a mid-epoch checkpoint, '
        'though they agree in a fresh run: %d of %d steps differ'
        % (sum(1 for x, y in zip(rows_a, rows_b) if x != y), len(rows_a)))


def test_resume_reproduces_the_uninterrupted_run():
    """A resumed run must equal the run it resumed, or the matched-step proof is about a
    schedule nobody trains on."""
    recs = _records()
    straight, order = _walk(_sampler(recs, 'M1'))

    s = _sampler(recs, 'M1')
    cut = len(order) // 3
    for g in order[:cut]:
        s.sample(g)
    s2 = _sampler(recs, 'M1')
    s2.load_state_dict(json.loads(json.dumps(s.state_dict())))
    resumed = [s2.sample(g) for g in order[cut:]]

    assert [x[0] for x in straight[cut:]] == [x[0] for x in resumed], (
        'resuming changed the rows a single arm draws, so a preemption silently alters '
        'the training population')


def test_group_keys_survive_the_state_dict_round_trip():
    """seen_groups is serialized as 'a|b' and restored with split('|', 1).

    If a group key component contains '|', that round-trip corrupts the key and the
    sampler resumes believing it has not yet seen groups it has. The failure is silent:
    the cursor is intact, so nothing raises -- the arm simply re-draws.
    """
    recs = _records()
    s = _sampler(recs, 'M1')
    order = s.epoch_order()
    for g in order[:50]:
        s.sample(g)
    before = set(s.seen_groups)
    s2 = _sampler(recs, 'M1')
    s2.load_state_dict(json.loads(json.dumps(s.state_dict())))
    assert s2.seen_groups == before, (
        'group keys did not survive serialization: %d of %d corrupted'
        % (len(before - s2.seen_groups), len(before)))
    assert before, 'nothing was seen, so this round-trip proved nothing'


def test_M1_and_M2_do_not_share_seen_groups_and_that_is_correct():
    """seen_groups legitimately differs between arms; the cursor legitimately does not.

    Recorded because it looks like a divergence and is not: seen_groups holds the
    (task, prompt_hash) key, so M1's and M2's sets are disjoint by namespace, while the
    _cursor keys -- which actually drive the draws -- are identical. A future reader
    comparing seen_groups across arms will see 0 overlap and reach for a fix.
    """
    recs = _records()
    a, b = _sampler(recs, 'M1'), _sampler(recs, 'M2')
    for g in a.epoch_order()[:40]:
        a.sample(g)
    for g in b.epoch_order()[:40]:
        b.sample(g)
    assert not (a.seen_groups & b.seen_groups), 'namespacing changed; revisit this test'
    assert set(a.state_dict()['cursor']) == set(b.state_dict()['cursor']), (
        'the cursor keys are what drive the draws and they must match across arms')


def test_resume_refuses_a_checkpoint_from_another_arm():
    """M2's cursor must not load into M1. The guard exists; this pins it, because a
    cross-arm resume would match the two arms by making one of them wrong."""
    recs = _records()
    m2 = _sampler(recs, 'M2')
    for g in m2.epoch_order()[:10]:
        m2.sample(g)
    # dataset_fingerprint is itself task-dependent, so it fires before the task-list
    # check. Either refusal is correct; this pins that ONE of them happens, rather than
    # pinning the message of whichever guard currently wins the race.
    with pytest.raises(ValueError, match='refusing to resume'):
        _sampler(recs, 'M1').load_state_dict(json.loads(json.dumps(m2.state_dict())))
