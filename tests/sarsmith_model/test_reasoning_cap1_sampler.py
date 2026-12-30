"""cap-1: one row per distinct normalized reasoning text per epoch, rotating the parent.

WHY A NEW SAMPLER RATHER THAN AN EXISTING ONE. `text_cap` is a LOSS WEIGHT -- the repeated row is
still drawn, encoded and batched, only its field weight is zeroed. `product_coverage` keys on
(prompt, output-fields) and its round 0 is one per PROMPT, so a hypothesis shared by many parents
appears once per PARENT in round 0 -- the exact repetition cap-1 removes, presented as coverage.
On the m5h safe panel 1,004 of 2,977 hypotheses sit under more than one parent, up to 52.

These tests assert the three properties the directive requires -- every text once per epoch, all
texts preserved, parents rotating before reuse -- plus determinism for resume.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from sarsmith_model.tasks import Record                      # noqa: E402
from sarsmith_model.trainer import reasoning_cap1_order      # noqa: E402


def _rec(parent, hyp, strat='s', prod='CCO', uid='u'):
    return Record(parent_smiles=parent, objective='potency', hypothesis=hyp, strategy=strat,
                  product=prod, paper_id='doc_1', pair_uid=uid, episode_uid='e', engine='t',
                  meta={})


def _panel():
    """One text under 3 parents, one under 2, one under 1 -- 3 texts, 6 rows."""
    return [_rec('P1', 'add a methyl', uid='a1'), _rec('P2', 'add a methyl', uid='a2'),
            _rec('P3', 'add a methyl', uid='a3'),
            _rec('P1', 'extend the linker', uid='b1'), _rec('P2', 'extend the linker', uid='b2'),
            _rec('P1', 'swap the ring', uid='c1')]


def test_one_row_per_distinct_text_per_epoch_and_all_texts_preserved():
    recs = _panel()
    for ep in range(6):
        order = reasoning_cap1_order(recs, 'P-H', seed=1, epoch=ep)
        assert len(order) == 3, 'expected one row per distinct text, got %d' % len(order)
        texts = {recs[i].get_field('hypothesis') for i, _ in order}
        assert texts == {'add a methyl', 'extend the linker', 'swap the ring'}


def test_parents_rotate_and_exhaust_before_reuse():
    """The 3-parent text must visit all three parents within any 3 consecutive epochs."""
    recs = _panel()
    seen = set()
    for ep in range(3):
        for i, _ in reasoning_cap1_order(recs, 'P-H', seed=1, epoch=ep):
            if recs[i].get_field('hypothesis') == 'add a methyl':
                seen.add(recs[i].get_field('parent_smiles'))
    assert seen == {'P1', 'P2', 'P3'}, 'parents did not exhaust before reuse: %s' % seen


def test_a_single_parent_text_repeats_because_it_has_no_alternative():
    """NOT a defect: with one row there is nothing to rotate to, and it must still appear."""
    recs = _panel()
    picks = set()
    for ep in range(5):
        for i, _ in reasoning_cap1_order(recs, 'P-H', seed=1, epoch=ep):
            if recs[i].get_field('hypothesis') == 'swap the ring':
                picks.add(i)
    assert len(picks) == 1


def test_deterministic_for_resume():
    recs = _panel()
    a = reasoning_cap1_order(recs, 'P-H', seed=7, epoch=3)
    b = reasoning_cap1_order(recs, 'P-H', seed=7, epoch=3)
    assert a == b
    assert any(reasoning_cap1_order(recs, 'P-H', seed=s, epoch=3) != a for s in range(8, 24))


def test_a_multi_output_task_keys_on_the_TUPLE_of_its_output_texts():
    """M3-R outputs (hypothesis, strategy): two rows collapse only if BOTH match.

    A single shared key would cap a field that had not repeated -- the per-field property
    reasoning_text_key exists for.
    """
    recs = [_rec('P1', 'same hyp', strat='strategy A', uid='x'),
            _rec('P2', 'same hyp', strat='strategy B', uid='y')]
    order = reasoning_cap1_order(recs, 'M3-R', seed=1, epoch=0)
    assert len(order) == 2, 'differing strategies must NOT collapse: got %d' % len(order)
    order_ph = reasoning_cap1_order(recs, 'P-H', seed=1, epoch=0)
    assert len(order_ph) == 1, 'for P-H the hypothesis alone is the key'


def test_rows_missing_a_required_field_are_skipped_not_keyed_as_empty():
    recs = _panel() + [_rec('P9', None, uid='z')]
    order = reasoning_cap1_order(recs, 'P-H', seed=1, epoch=0)
    assert len(order) == 3
    assert all(recs[i].get_field('hypothesis') is not None for i, _ in order)


def test_product_transfer_preserves_aromaticity_and_deduplicates_spellings():
    rows = [_rec('CO', 'h', prod=y, uid=str(i))
            for i, y in enumerate(['c1ccccc1', 'C1CCCCC1', 'C1=CC=CC=C1'])]
    for task in ['M1', 'M3-M']:
        selected = {i for i, _ in reasoning_cap1_order(rows, task)}
        assert len(selected) == 2 and 1 in selected
