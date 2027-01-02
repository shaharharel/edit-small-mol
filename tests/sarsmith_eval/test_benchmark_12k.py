import pytest
from sarsmith_eval.references.build import benchmark_exposure_universes
from sarsmith_eval.splits.sarsmith12k import validate_campaign,VERSION,HISTORICAL_SHA256

def test_projection_and_seal():
    cfg=dict(version=VERSION,assignment=HISTORICAL_SHA256,generation_split='test',
             prefixes=[1,2,5,10,20],budget=20,inference_enabled=False)
    assert validate_campaign(cfg)
    with pytest.raises(PermissionError):
        validate_campaign(dict(cfg,inference_enabled=True))
    with pytest.raises(ValueError):
        validate_campaign(dict(cfg,generation_split='E2Dev'))

def test_nested_references_preserve_publication():
    rows=[dict(prompt_group_M2='g',parent_key='CC',product_key=y,episode_uid=e,paper_id='p')
          for y,e in [('CO','a'),('CN','b'),('CS','a'),('CCN','c')]]
    refs=benchmark_exposure_universes(rows[:2],rows)['g']
    assert refs.D=={'CO','CN'} and refs.E==refs.D|{'CS'} and refs.P==refs.E|{'CCN'}


def test_corpus_both_directions_and_common_exclusion():
    from sarsmith_eval.audit.corpus import audit_universes,exposure_flags
    pairs={('CO','CC'),('CC','CO')}
    flags=exposure_flags('CO','CC',pairs,{'CO','CC'})
    assert flags['forward'] and flags['reverse']
    rows=[dict(prompt_group_M2='g',parent_key='CC',product_key=y,episode_uid=e,paper_id='p')
          for y,e in [('CN','a'),('CO','b')]]
    refs=benchmark_exposure_universes(rows[:1],rows)
    totals,clean=audit_universes(refs,pairs,{'CO','CC'},{s:{} for s in ['CO','CC','CN']},set())
    assert not clean and totals['P']['queries']['either']==1
    assert totals['D']['queries']['either']==0


def test_directional_single_cut():
    from sarsmith_eval.baselines.mine_transforms import single_cut_index,single_cut_edits
    a,b=map(single_cut_index,['Fc1ccccc1','Clc1ccccc1'])
    edits=single_cut_edits(a,b)
    assert edits and edits=={(y,x) for x,y in single_cut_edits(b,a)}
    assert not single_cut_index('CC.Cl')


def test_vector_ci_and_field_units(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'experiments/covalentformer/v9_3_1'))
    from paper_clustered_uncertainty import clustered_ci,clustered_ci_columns
    from reasoning_specificity import field_units
    papers=['a','a','a','b','b','c']
    vals=[1,0,1,-1,1,-1]
    result=clustered_ci_columns(papers,[[v,-v] for v in vals],n_boot=500)
    assert result[0]==clustered_ci(dict(a=vals[:3],b=vals[3:5],c=vals[5:]),n_boot=500)[:3]
    rows=[dict(query_id='1',attempts=[dict(raw_text='<hypothesis>H</hypothesis><strategy>S</strategy>')]),
          dict(query_id='2',plans=[dict(hypothesis='H',strategy='S')],attempts=[dict(plan_index=0)]*2)]
    assert list(field_units(rows,'strategy',2))==[('1','S'),('2','S')]


def test_m5_field_counts(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'experiments/covalentformer/v9_3_1'))
    from reasoning_specificity import field_units
    rows=[dict(query_id='x',plans=[dict(hypothesis_index=i%5,hypothesis='H',strategy='S') for i in range(10)],
               attempts=[dict(plan_index=i%10) for i in range(20)])]
    assert len(list(field_units(rows,'hypothesis',20)))==5
    assert len(list(field_units(rows,'strategy',20)))==10
    assert len(list(field_units(rows,'strategy',2)))==2


def test_mol2mol_descriptive_only():
    from sarsmith_eval.splits.sarsmith12k import official_populations,validate_comparison
    assert official_populations('M5')==['Test-Full']
    assert official_populations('Mol2Mol')==['Test-Full','Test-Clean']
    for pair in [('Test-Clean','Test-Full'),('Test-Clean','Test-Clean')]:
        with pytest.raises(ValueError):
            validate_comparison(*pair)


def test_no_molecule_from_reasoning():
    from sarsmith_eval.baselines.lm.parsing import parse_benchmark_product as parse
    h='<hypothesis>CCCNC(=O)CCC</hypothesis><strategy>replace Cl</strategy>'
    assert not parse(h).ok
    assert parse(h+'<product>CCN</product>').smiles==parse('PRODUCT: CCN').smiles=='CCN'
    assert not parse(h+'<product>CCN').ok
    assert not parse('<product>CCN</product><product>CCO</product>').ok


def test_method_release_rejects_unvalidated_and_drift(tmp_path):
    import json
    from pathlib import Path
    from sarsmith_eval.splits.sarsmith12k import validate_method_release,digest
    p=tmp_path/'code';p.write_text('frozen')
    path=Path("configs/sarsmith12k_v1.json")
    if path.exists():
        c=json.loads(path.read_text())
    else:
        # Clean checkout fixture for guard logic. No real release or model is exposed.
        names="frequent random Mol2Mol DrugAssist ChemDFM-direct ChemDFM-reasoning Qwen3-8B MolOptAgent-7B M1 M3 M5".split()
        c=dict(version=VERSION,assignment=HISTORICAL_SHA256,generation_split="test",
               prefixes=[1,2,5,10,20],budget=20,inference_enabled=False,mask_sha256="fixture",
               arms=[dict(model=name,attempts=10400,scorecards=["Test-Full"]+
                          (["Test-Clean"] if name=="Mol2Mol" else [])) for name in names])
    evidence=dict(model='Mol2Mol',qualified=True,sealed=True,identity='prior')
    with pytest.raises(PermissionError):validate_method_release(c,'Mol2Mol',evidence)
    c.update(protocol='frozen',integrity_review_passed=True,exposure_verified=True,code_hashes={str(p):digest(p)})
    assert validate_method_release(c,'Mol2Mol',evidence)
    with pytest.raises(PermissionError):validate_method_release(c,'M1',dict(evidence,model='M1'))
    with pytest.raises(PermissionError):validate_method_release(c,'Qwen3-8B',evidence)
    p.write_text('changed')
    with pytest.raises(PermissionError):validate_method_release(c,'Mol2Mol',evidence)
