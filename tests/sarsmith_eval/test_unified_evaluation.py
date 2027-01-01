"""Exercise the shared scoring path without model weights, generation, or remote calls."""
from pathlib import Path
import sys
import json
import pytest

ROOT=Path(__file__).resolve().parents[2]
for folder in ('experiments/sarsmith_round2','experiments/sarsmith_takeover/evaluation',
               'experiments/covalentformer/v9_3_1'):
    sys.path.insert(0,str(ROOT/folder))
from sarsmith_eval import evaluate as cli
from sarsmith_eval.io.evaluation import normalize, references, flat
from sarsmith_eval.scoring import computational as core


@pytest.fixture
def data(tmp_path,monkeypatch):
    monkeypatch.setattr(cli,'ENCODER',tmp_path/'not-available')
    refs=tmp_path/'r.jsonl'
    refs.write_text(json.dumps(dict(query_id='q',paper_id='pub',parent='CCO',objective='safer',
        D=['CCN','CCC'],E=['CCC','CCN','CCCl'],P=['CCC','CCN','CCCl','CCBr'])))
    return refs,references(refs)['q']


def test_failures_and_missing(data):
    _,ref=data
    a=[dict(attempt_index=0,raw_text='bad output',smiles='CCC'),dict(attempt_index=2,smiles='CCN')]
    with pytest.raises(ValueError,match='gaps'):
        normalize('direct','q',dict(attempts=a),ref)
    d=normalize('direct','q',dict(attempts=a,budget=4),ref)
    x=core.evaluate(d,ref,'abc',[1,3,4,5])
    assert not x['plans']
    u,v,w=x['queries']
    assert u['valid']==0 and v['hit_D']==1 and v['recall_D']==0.5
    assert w['valid']==0.25 and w['missing_slots']==2
    assert w['truncated'] is None and w['hit_S'] is None and w['strict_schema'] is None


def test_shared_hierarchy(data):
    _,ref=data
    a=[dict(product=y,plan_index=p,hypothesis_index=0,hypothesis='More polar',strategy=s)
       for y,p,s in [('CCN',9,'Add an amine'),('CCCl',3,'Add chlorine'),
                     ('CCN',9,'Add an amine'),('CCBr',3,'Add chlorine')]]
    d=normalize('hierarchical','q',dict(attempts=a),ref)
    x=core.evaluate(d,ref,'abc',[4])
    r=x['queries'][0]
    assert len(x['plans'])==2 and r['R1_hypothesis_draws']==1
    assert r['R1_strategy_draws']==2 and r['R1_complete']==1
    assert r['R5_edit_n_within']==2 and r['R5_edit_n_between']==4
    assert r['R2_pair_similarity'] is None
    a[-1]['strategy']='wrong'
    with pytest.raises(ValueError,match='conflicting'):
        normalize('hierarchical','q',dict(attempts=a),ref)


def test_multimethod_cache_and_prefix_integrity(data,tmp_path,monkeypatch):
    refs,ref=data
    p=tmp_path/'p.jsonl'
    out=tmp_path/'out'
    rows=[dict(model=m,query_id='q',attempt_index=i,product_smiles_raw='CCC')
          for m in ('one','two') for i in (1,0)]
    p.write_text('\n'.join(map(json.dumps,rows)))
    args=['sarsmith','--predictions',str(p),'--references',str(refs),'--output',str(out),
          '--compute-only','--k','1,2']
    monkeypatch.setattr(sys,'argv',args)
    cli.main()
    cli.main()
    assert json.loads((out/'manifest.json').read_text())['cache']=={'cached':2}
    rows[0]['product_smiles_raw']='CCO'
    p.write_text('\n'.join(map(json.dumps,rows)))
    cli.main()
    assert json.loads((out/'manifest.json').read_text())['cache']=={'cached':1,'computed':1}
    p.write_text('\n'.join(map(json.dumps,rows+[rows[0]])))
    with pytest.raises(ValueError,match='duplicate'):
        cli.main()
    assert len((out/'queries.jsonl').read_text().splitlines())==4
    with pytest.raises(ValueError,match='bounded pilot'):
        monkeypatch.setattr(sys,'argv',args+['--reasoning-judge','codex'])
        cli.main()


def test_secondary_diagnostics():
    from sarsmith_eval.report.secondary import cross_paper
    refs={p:dict(parent='CCC',paper_id=p) for p in ('a','b')}
    for field in ('hypothesis','strategy'):
        s=cross_paper([('a','increase solubility'),('b','Increase solubility')],field,refs)
        assert s['reuse']['cross_paper_reuse']['n_hypotheses']==1
        assert s['near_duplicate']['cross_paper']['n_pairs']==1
        assert not s['chemical_association']['examinable']


def test_reference_alignment_keeps_a_single_published_pair(data,monkeypatch):
    import numpy as np
    _,ref=data
    ref.plans=[dict(H='h0',S='s0'),dict(H='h1',S='s1')]
    # The best H and best S belong to different published plans.
    vec={x:np.array(v) for x,v in dict(h=[1.,0.],s=[0.,1.],h0=[1.,0.],s0=[1.,0.],
        h1=[0.6,0.8],s1=[0.,1.],safer=[0.,1.]).items()}
    monkeypatch.setattr(core,'embeddings',lambda texts,path:vec)
    d=normalize('joint','q',dict(attempts=[dict(hypothesis='h',strategy='s',smiles='CCN')]),ref)
    result=core.evaluate(d,ref,'abc',[1],encoder=True)
    plan=result['plans'][0]
    assert plan['matched_reference_index']==1
    assert plan['h_ref_in_pair']==0.6 and plan['s_ref_in_pair']==1.0
    assert result['queries'][0]['R2_pair_similarity']==0.8
    assert 'R5_molecular_delta' not in result['queries'][0]


def test_reference_identity_and_series_eligibility(data):
    path,ref=data
    row=json.loads(path.read_text())
    row['verified_series']=['CCC','CCN']
    path.write_text(json.dumps(row))
    ref=references(path)['q']
    doc=normalize('direct','q',dict(attempts=[dict(smiles='CCC')]),ref)
    result=core.evaluate(doc,ref,'abc',[1])['queries'][0]
    assert result['hit_S']==1 and result['recall_S']==0.5
    row['plans']=[dict(H='h',S='s',Y='CCl')]
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError,match='outside direct'):
        references(path)
