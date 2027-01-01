"""Ordered CPU baselines for sealed 12K releases or validation-only verification."""
import dataclasses,os,sys,time,json,fcntl
from pathlib import Path
from sarsmith_eval.baselines.mine_transforms import TransformVocabulary
from sarsmith_eval.baselines.rules import generate
from sarsmith_eval.adapters.sequence_based import Mol2MolAdapter
from sarsmith_eval.generation.interface import GenerationQuery,Mode
from sarsmith_eval.splits.sarsmith12k import digest
root=Path.home()/'Documents/SARsmith/final'
def run(name,official=False,validation_dir=None):
 assert not (official and validation_dir)
 assert name in ['frequent','random','Mol2Mol']
 if name=='Mol2Mol':
  import torch
  torch.set_num_threads(3)
  engine=Mol2MolAdapter()
  assert engine.verify_prior()['matches']
  identity=engine.verify_prior()['sha256']
  engine.load()
 else:
  engine=TransformVocabulary.from_json(str(root/'rules.json'))
  identity=digest(root/'rules.json')
 if official:
  policy=json.loads((root/'protocol.json').read_text())
  assert policy['protocol']=='frozen' and policy['integrity_review_passed'] and policy['exposure_verified']
  from sarsmith_eval.splits.sarsmith12k import validate_method_release
  evidence=policy['verified_native'][name]
  validate_method_release(policy,name,evidence)
  assert evidence['identity']==identity
  assert all(digest(Path(p))==v for p,v in policy['code_hashes'].items())
  file=root/'test_XG.jsonl'
  assert digest(file)=='c78de1ca0d2871d570768d37e97173d557826acc5ce5333064360f67836298ca'
 else:file=root/'validation_inputs.jsonl'
 output=root/('sealed' if official else 'validation')/name
 if validation_dir is not None:
  from experiments.sarsmith_round2.infer import queries
  inputs={x['query_id']:x for x in map(json.loads,(root/'validation_XG.jsonl').open())}
  assert len(inputs)==308 and {(r['query_id'],r['X'],r['G']) for r in queries(validation_dir.parent.parent,'qualification')}=={(q,x['parent_smiles'],x['goal_text']) for q,x in inputs.items()}
  panel=set(inputs)
  if name=='Mol2Mol':
   mask=validation_dir/'validation_clean_ids.txt'
   meta=json.loads((validation_dir/'exposure_totals.json').read_text())
   panel=set(mask.read_text().splitlines())
   assert digest(mask)==meta['mask_sha256'] and len(panel)==meta['clean'] and meta['full']==308 and panel<=inputs.keys()
  else:
   assert identity=='b26e4f4bfbf613b3bee25887c2033c6d2f8f045d248c379ca1c4d230b31b393e'
   assert digest(root/'production/Complete_train.jsonl')=='8db4b7d020378bd21cbcf50cfc7e053db17c4170824ce4a775e8d22deefdb820'
  pilots={(r['parent_smiles'],r['goal_text']):r['query_id'] for r in map(json.loads,file.open())}
  output=validation_dir/name
 output.mkdir(mode=0o700,exist_ok=True,parents=True)
 lock=(output/'worker.lock').open('a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for x in (map(json.loads,file.open()) if validation_dir is None else (inputs[q] for q in sorted(panel))):
  q=x['query_id']
  dest=output/(q+'.json')
  if validation_dir is not None and not dest.exists():
   old=pilots.get((x['parent_smiles'],x['goal_text']))
   if old:
    prior=root/'validation'/name/(old+'.json')
    saved=json.loads(prior.read_bytes())
    assert saved['checkpoint']==(engine.checkpoint_id if name=='Mol2Mol' else identity)
    assert len(saved['attempts'])==20
    for i,r in enumerate(saved['attempts']):
     assert r['query_id']==old and r['attempt_index']==i and r['seed']==20261222
     r['query_id']=q
    saved.update(checkpoint=identity,source=str(prior),source_sha=digest(prior),original_id=old,input=x)
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(saved));tmp.replace(dest)
  if dest.exists():
   doc=json.loads(dest.read_text())
   assert len(doc['attempts'])==20 and all(r['query_id']==q and r['attempt_index']==i for i,r in enumerate(doc['attempts']))
   if official or validation_dir is not None:assert doc['checkpoint']==identity
   continue
  start=time.monotonic()
  if name=='Mol2Mol':
   rows=engine.run(GenerationQuery(q,Mode.A,x['parent_smiles']),k=20,seed=20261222,condition_id='direct')
  else:rows=generate(engine,x['parent_smiles'],query_id=q,method=name+'_edit',k=20,seed=20261222)
  recs=[dataclasses.asdict(r) for r in rows]
  assert len(recs)==20 and all(r['query_id']==q and r['attempt_index']==i for i,r in enumerate(recs))
  tmp=dest.with_suffix('.tmp')
  record=dict(checkpoint=identity,attempts=recs,seconds=time.monotonic()-start)
  if validation_dir is not None:record.update(input=x,seed=20261222,implementation=digest(Path(__file__)))
  tmp.write_text(json.dumps(record))
  tmp.replace(dest)
 print(name,len(list(output.glob('*.json'))),flush=True)
if __name__=='__main__':
 flags=sys.argv[2:]
 assert flags in ([],['--official'],['--validation308'])
 run(sys.argv[1],flags==['--official'],root.parent/'round2/wave1/baselines-validation' if flags==['--validation308'] else None)
