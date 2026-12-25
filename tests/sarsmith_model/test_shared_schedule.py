"""M1 and M2 must consume matched underlying training examples.

The order requires one common seeded prompt->plan->product exposure schedule for M1 and M2,
shared at row-ID level BEFORE task-specific inputs are rendered, and asks for identical
exposures at matched steps to be tested directly. This file is that test.

The defect it pins, measured before the fix on the v2 panel:

    matched steps    890
    identical PAPER  890/890  100.0%
    identical PLAN   884/890   99.3%
    identical ROW    575/890   64.6%

Every draw was seeded on ``group_key[1]``, which is ``prompt_group_key(rec, task, ...)`` --
a hash of the task AND of the task-rendered prompt body. The schedule was therefore derived
FROM the rendered input, the one thing that cannot be shared between arms.

Two measurements worth keeping, because each refuted something that looked obvious:

* **100% paper agreement was never evidence.** No group holds more than one paper, so
  rotation over a one-element list cannot diverge however it is keyed. An agreement that
  is structural proves nothing about the mechanism it appears to vindicate.
* **Dropping the literal ``task`` from the bucket lists fixes nothing** -- tried, measured
  at 570/890 (slightly worse), reverted. ``group_key[1]`` already carries the task.
"""
import json
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
PANEL = os.path.join(ROOT, "data", "covf_v93_panels", "matched_core_train_v2.jsonl")

pytestmark = pytest.mark.skipif(
    not os.path.exists(PANEL),
    reason="needs the live v2 training panel; this test is about the real schedule, and a "
           "fixture small enough to ship could not exercise the multi-plan and multi-product "
           "groups that are the whole point")


def _records():
    from sarsmith_model.sampling import Record
    out = []
    for line in open(PANEL):
        x = json.loads(line)
        out.append(Record(**{k: v for k, v in x.items()
                             if k in Record.__dataclass_fields__}))
    return out


def _draws(task, epoch):
    from sarsmith_model.sampling import GroupedSampler
    s = GroupedSampler(_records(), [task], "none", 20261222)
    s.epoch = epoch
    return {s.shared_group_id[g]: s.sample(g) for g in s.epoch_order()}


@pytest.mark.parametrize("epoch", [0, 1, 2])
def test_M1_and_M2_draw_the_same_row_at_every_matched_step(epoch):
    a, b = _draws("M1", epoch), _draws("M2", epoch)
    assert set(a) == set(b), "the two arms do not even cover the same groups"
    bad = [k for k in a if a[k][0] != b[k][0]]
    assert not bad, (
        "%d of %d matched steps draw a different row in epoch %d. This is the launch blocker: "
        "an M1-vs-M2 comparison would differ in architecture AND in training products."
        % (len(bad), len(a), epoch))


@pytest.mark.parametrize("epoch", [0, 1, 2])
def test_M1_and_M2_draw_the_same_plan_at_every_matched_step(epoch):
    """Separate from the row check, because plan agreement was the near-miss.

    Row agreement implies plan agreement, so this looks redundant -- it is not. The pre-fix
    state had 884/890 plan agreement, and the obvious reading of "100% same paper, all
    divergences same-paper" was that only products diverged. Six did not. An assertion that
    would have caught that is worth keeping even once a stronger one passes.
    """
    a, b = _draws("M1", epoch), _draws("M2", epoch)
    bad = [k for k in a if a[k][1] != b[k][1]]
    assert not bad, "%d of %d steps draw a different plan in epoch %d" % (len(bad), len(a), epoch)


def test_the_groupings_were_already_identical_so_the_fix_is_a_seed_not_a_regrouping():
    """Pins the measurement the fix rests on.

    If M1 and M2 ever stop grouping identically, a shared seed no longer makes their draws
    matched and this whole approach needs revisiting -- loudly, not by the row test quietly
    starting to compare different things.
    """
    from sarsmith_model.sampling import GroupedSampler
    recs = _records()
    sets = {}
    for task in ("M1", "M2"):
        s = GroupedSampler(recs, [task], "none", 20261222)
        sets[task] = sorted(
            tuple(sorted(i for p in g for pl in g[p] for ck in g[p][pl] for i in g[p][pl][ck]))
            for g in s.groups.values())
    assert sets["M1"] == sets["M2"], (
        "M1 and M2 no longer partition the rows identically; the shared group id can no "
        "longer mean 'the same underlying examples'")


def test_the_shared_group_id_does_not_depend_on_the_task():
    from sarsmith_model.sampling import GroupedSampler
    recs = _records()
    ids = {}
    for task in ("M1", "M2"):
        s = GroupedSampler(recs, [task], "none", 20261222)
        ids[task] = sorted(s.shared_group_id.values())
    assert ids["M1"] == ids["M2"]
    assert len(set(ids["M1"])) == len(ids["M1"]), (
        "shared group ids collide, so two different groups would share a draw seed")
