"""Matched-seed plan intervention -- the causal test for M3's plan-conditioned clustering.

The clustering result as it stands shows the plan changes WHICH molecules appear (within-plan
Tanimoto advantage +0.0301, CI [+0.0219, +0.0390], 41 of 46 queries positive, shuffled null
centred on zero). It does NOT show the plan changes them CORRECTLY. Only substituting the plan
while holding the sampling seed and every decoding setting fixed can separate those.

THE MOST EXPENSIVE FAILURE AVAILABLE HERE IS A SILENT NO-OP. A plan swap that never reaches the
model's input produces a clean null, and a clean null reads as "the reasoning does nothing" --
a false negative that would be believed, because it is the answer a sceptic expects. Two guards:

  - The non-vacuity test renders the ACTUAL prompt body and asserts the substituted plan text is
    in it and the original is not. Asserting on the config would prove only that the config was
    written.
  - A task that does not take the plan as INPUT is REFUSED. Only M3-M (and the disabled partials
    P-MH/P-MS) carry hypothesis and strategy in the prompt; M1, M2 and M3-R carry only the SMILES
    and the objective, so a swap on those is vacuous BY CONSTRUCTION and would produce exactly
    the clean null above.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from sarsmith_model.plan_intervention import (  # noqa: E402
    MODES, assign_plans, apply_assignment, intervened_prompt, task_accepts_plan,
)
from sarsmith_model.tasks import Record, render_prompt_body  # noqa: E402


def _recs(n=6):
    return [Record(parent_smiles='C' * (i + 1) + 'O', objective='increase potency %d' % i,
                   hypothesis='HYP_%d the ring is metabolised' % i,
                   strategy='STRAT_%d replace with a bioisostere' % i,
                   product='C' * (i + 1) + 'N', plan_id='plan_%d' % i,
                   pair_uid='uid_%d' % i, paper_id='doc_%d' % i)
            for i in range(n)]


# --------------------------------------------------------------------------------------
# NON-VACUITY: the substituted plan must reach the MODEL INPUT, not merely the config
# --------------------------------------------------------------------------------------

def test_the_substituted_plan_REACHES_THE_RENDERED_PROMPT_and_the_original_is_GONE():
    """The single most important test in this file.

    Renders the real prompt body that the model is given. A swap that updated only a config
    field would pass every other test here and produce a clean null in production.
    """
    recs = _recs(4)
    asg = assign_plans(recs, 'shuffled', seed=20261227)
    for rec, a in zip(recs, asg):
        prompt = intervened_prompt(rec, 'M3-M', a)
        src = recs[a.source_index]
        assert src.hypothesis in prompt, 'substituted hypothesis never reached the prompt'
        assert src.strategy in prompt, 'substituted strategy never reached the prompt'
        assert rec.hypothesis not in prompt, 'the ORIGINAL plan is still in the prompt'
        assert rec.strategy not in prompt
        # and the non-plan inputs are untouched, or this is not a plan intervention
        assert rec.parent_smiles in prompt
        assert rec.objective in prompt


def test_the_prompt_differs_from_the_UNINTERVENED_one_which_is_the_control_for_the_above():
    """Guards the guard: if render_prompt_body ignored the plan entirely, the test above
    could pass vacuously on a task whose prompt never shows it."""
    recs = _recs(4)
    asg = assign_plans(recs, 'shuffled', seed=20261227)
    base = render_prompt_body(recs[0], 'M3-M')
    got = intervened_prompt(recs[0], 'M3-M', asg[0])
    assert got != base
    # and under the REAL mode it must be byte-identical to the unintervened prompt
    real = assign_plans(recs, 'real', seed=20261227)
    assert intervened_prompt(recs[0], 'M3-M', real[0]) == base


# --------------------------------------------------------------------------------------
# a task that cannot carry a plan must REFUSE, not return a clean null
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize('task', ['M1', 'M2', 'M3-R'])
def test_a_task_that_does_not_take_the_plan_as_INPUT_is_refused(task):
    assert task_accepts_plan(task) is False
    recs = _recs(3)
    a = assign_plans(recs, 'shuffled', seed=1)[0]
    with pytest.raises(ValueError, match='does not take'):
        intervened_prompt(recs[0], task, a)


def test_M3_M_accepts_the_plan_so_the_refusal_above_is_not_blanket():
    assert task_accepts_plan('M3-M') is True


# --------------------------------------------------------------------------------------
# the three modes
# --------------------------------------------------------------------------------------

def test_real_mode_is_the_IDENTITY_and_reports_itself_as_unchanged():
    recs = _recs(5)
    for a in assign_plans(recs, 'real', seed=7):
        assert a.source_index == a.target_index
        assert a.plan_text_changed is False


def test_cross_parent_never_takes_a_plan_from_the_SAME_parent():
    recs = _recs(6)
    for a in assign_plans(recs, 'cross_parent', seed=7):
        assert recs[a.source_index].parent_smiles != recs[a.target_index].parent_smiles
        assert a.plan_text_changed is True


def test_shuffled_is_a_DERANGEMENT_so_no_record_silently_keeps_its_own_plan():
    """A permutation with fixed points would leave some records unintervened while being
    reported as the null, diluting the null toward the real condition."""
    recs = _recs(8)
    asg = assign_plans(recs, 'shuffled', seed=7)
    assert all(a.source_index != a.target_index for a in asg)
    assert sorted(a.source_index for a in asg) == list(range(8))  # a permutation, not a resample


def test_an_unknown_mode_is_refused_and_MODES_is_the_only_vocabulary():
    with pytest.raises(ValueError, match='mode'):
        assign_plans(_recs(3), 'nudge_it_a_bit', seed=1)
    assert set(MODES) == {'real', 'cross_parent', 'shuffled'}


def test_cross_parent_REFUSES_when_every_record_shares_one_parent():
    """Returning the identity here would report a control that silently did nothing."""
    recs = [Record(parent_smiles='CCO', objective='o%d' % i, hypothesis='h%d' % i,
                   strategy='s%d' % i, plan_id='p%d' % i) for i in range(4)]
    with pytest.raises(ValueError, match='different parent'):
        assign_plans(recs, 'cross_parent', seed=1)


# --------------------------------------------------------------------------------------
# determinism, isolation, and what must NOT be in scope
# --------------------------------------------------------------------------------------

def test_the_assignment_is_deterministic_in_the_seed_and_SENSITIVE_to_it():
    recs = _recs(8)
    a1 = [a.source_index for a in assign_plans(recs, 'shuffled', seed=11)]
    a2 = [a.source_index for a in assign_plans(recs, 'shuffled', seed=11)]
    a3 = [a.source_index for a in assign_plans(recs, 'shuffled', seed=12)]
    assert a1 == a2
    assert a1 != a3


def test_applying_an_assignment_does_NOT_MUTATE_the_original_record():
    """The real plan must survive the intervention: it is the matched condition."""
    recs = _recs(3)
    before = (recs[0].hypothesis, recs[0].strategy)
    asg = assign_plans(recs, 'shuffled', seed=3)
    new = apply_assignment(recs[0], asg[0])
    assert (recs[0].hypothesis, recs[0].strategy) == before
    assert (new.hypothesis, new.strategy) != before


def test_the_intervention_carries_NO_DECODING_OR_SAMPLING_SETTINGS():
    """The whole design is that decoding is held fixed, so this layer must not be able to
    change it. A field named here would be a field someone could set per-arm."""
    a = assign_plans(_recs(3), 'shuffled', seed=1)[0]
    d = a.as_dict()
    for forbidden in ('temperature', 'top_p', 'top_k', 'max_new_tokens', 'do_sample',
                      'num_return_sequences', 'sampling_seed', 'budget_k', 'decoding'):
        assert forbidden not in d, forbidden
    assert d['intervention_seed'] == 1   # named so it cannot be confused with a sampling seed


def test_provenance_records_BOTH_plan_ids_so_a_swap_is_auditable_after_the_fact():
    recs = _recs(4)
    for a in assign_plans(recs, 'shuffled', seed=5):
        d = a.as_dict()
        assert d['source_plan_id'] == recs[a.source_index].plan_id
        assert d['original_plan_id'] == recs[a.target_index].plan_id
        assert d['mode'] == 'shuffled'
