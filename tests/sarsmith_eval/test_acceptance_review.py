"""Independent acceptance probes for CovalentFormer_evaluation_review.zip (63da7f7c).
Copy into the unpacked root. Run python -m pytest -q test_covalentformer_review.py
These are intentionally red on the reviewed snapshot. If APIs change, port the
scenarios to the new interface, including the end-to-end prediction reader.
"""
from dataclasses import replace
from datetime import date
import pytest
from src.covalentformer_eval.generation.interface import build_query, Mode, LeakageRefusal
from src.covalentformer_eval.io.predictions import parse_row, attempts_for_query, reconcile, PredictionContractError
from src.covalentformer_eval.scoring.metrics import AttemptStream, score_query
from src.covalentformer_eval.references.build import build_reference_sets
from src.covalentformer_eval.programs.historical import ProgrammeStep, score_step

def pred():
    return parse_row(dict(query_id='q',method_id='m',seed=1,attempt_index=0,
        checkpoint='x',condition_id='test',status='ok',product_smiles_raw='CCO'))

def test_c_allows_supplied_hypothesis_without_pocket():
    q=build_query('q','CC',Mode.C,goal_text='Increase potency',
                  context={'hypothesis_text':'Improve polar contacts'})
    assert 'Improve polar contacts' in str(q.as_model_input())

@pytest.mark.parametrize('ctx',[{'parent_smiles':'CCC'},
    {'pocket_residues':[{'outcome_quote':'hidden evidence'}]}])
def test_context_cannot_override_inputs_or_smuggle_evidence(ctx):
    with pytest.raises((LeakageRefusal,ValueError,TypeError)):
        build_query('q','CC',Mode.C,goal_text='Improve potency',context=ctx).as_model_input()

def test_episode_reference_from_identified_episode():
    rows=[dict(paper_id='p',episode_uid='e',parent_key='CC',product_key='CCO'),
          dict(paper_id='p',episode_uid='e',parent_key='CO',product_key='COC')]
    r=build_reference_sets(rows)['CC'].as_dict()
    assert r.get('E')=={'CCO','COC'}

def test_invalid_status_cannot_win():
    p=replace(pred(),status='invalid')
    raw=attempts_for_query([p],'q','m')
    assert score_query(AttemptStream('q','CC',raw),{'D':{'CCO'}},1).hit['D']==0

def test_missing_tail_costs_attempts():
    s=score_query(AttemptStream('q','CC',['CCO']),{'D':{'CCO'}},50)
    assert s.validity==pytest.approx(.02) and s.non_parent_yield==pytest.approx(.02)

def test_do_not_pool_seeds_implicitly():
    p=pred()
    try:
        out=attempts_for_query([p,replace(p,seed=2)],'q','m')
    except (ValueError,PredictionContractError):
        return
    assert len(out)==1, 'Require explicit seed or reject mixed streams'

def test_out_of_budget_index_does_not_fill_missing_slot():
    p=pred()
    try:
        r=reconcile([p,replace(p,attempt_index=99)],{'m':2})
    except (ValueError,PredictionContractError):
        return
    assert not r['all_accounted_for']

def test_hidden_future_successor_can_score_in_replay():
    # Chronological replay only. The successor must never be exposed in inputs.
    s=ProgrammeStep('s','example','CC',date(2015,1,1),
        references=[dict(smiles='CCO',published='2016-01-01')])
    assert score_step(s,['CCO'],k=1).hit==1
