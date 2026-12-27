"""Independent probes for the model slice at 9d3b482.
Run from repo root with PYTHONPATH=src python -m pytest -q test_cf_model_handoff.py.
When refactoring, preserve each invariant at the corresponding public entry point.
"""
import pytest
import torch
from sarsmith_model.tasks import COMPLETE_TASKS, PARTIAL_TASKS, Record, TASK_SPECS, eligible_tasks
from sarsmith_model.masking import field_losses
from sarsmith_model.sampling import GroupedSampler

def row(product='CCN', **updates):
    kw=dict(parent_smiles='CCO',objective='goal',hypothesis='reason',strategy='plan',
            product=product,paper_id='p',episode_uid='e')
    return Record(**dict(kw,**updates))

def test_complete_and_partial_contract():
    # 11 since M5-S (X,G,H -> S) was added as an authorized additive entry. The count is kept
    # as a guard against UNINTENDED task-table changes, so the name is asserted beside it:
    # a bare number that moves tells the next reader nothing about why.
    assert len(TASK_SPECS)==11
    assert 'M5-S' in TASK_SPECS
    # M5-S is deliberately in NEITHER COMPLETE_TASKS nor PARTIAL_TASKS: those tuples are only
    # used as DEFAULTS when --tasks is omitted, and M5-S must never be a default. It is
    # reachable explicitly via --tasks, which looks up TASK_SPECS directly.
    assert 'M5-S' not in COMPLETE_TASKS and 'M5-S' not in PARTIAL_TASKS
    assert set(eligible_tasks(row()))=={'M1','M2','M3-R','M3-M'}
    assert 'P-XY' in eligible_tasks(row(objective=None),include_partial=True)

def test_actual_train_loss_keeps_gradient_and_shift():
    logits=torch.zeros(1,6,8,requires_grad=True)
    labels=torch.tensor([[-100,-100,1,2,3,-100]])
    v=field_losses(logits, labels, [('hypothesis',2,3),('product',3,5)])['_weighted_mean']
    assert isinstance(v,torch.Tensor) and v.requires_grad
    v.backward()
    g=logits.grad.abs().sum(-1)[0]
    assert g[0]==0 and g[4:].sum()==0 and (g[1:4]>0).all()
    torch.testing.assert_close(g[1],g[2]+g[3])

def test_missing_never_becomes_supervised_text():
    r=row(hypothesis=float('nan'))
    assert r.get_field('hypothesis') is None
    assert 'M3-R' not in eligible_tasks(r)

@pytest.mark.parametrize('task,n',[('M3-R',1),('M3-M',2)])
def test_fanout_means_distinct_task_completions(task,n):
    rows=[row(),row(),row('CCC')]
    sam=GroupedSampler(rows,[task])
    assert sam.fanout_report()[task]['max_fanout']==n
    k=next(iter(sam.groups))
    if task=='M3-M':
        for _ in range(3):
            assert {rows[sam.sample(k)[0]].product for i in range(2)}=={'CCC','CCN'}

def test_rotation_restores_at_next_draw():
    rows=[row(),row('CCC'),row('CCCl')]
    a,b=(GroupedSampler(rows,['M3-M']) for _ in range(2))
    k=next(iter(a.groups))
    a.sample(k)
    import json
    b.load_state_dict(json.loads(json.dumps(a.state_dict())))
    assert [a.sample(k) for _ in range(6)]==[b.sample(k) for _ in range(6)]
