"""Ordered CPU baselines for sealed 12K releases or validation-only verification."""
import dataclasses,os,sys,time,json,fcntl
from pathlib import Path
from sarsmith_eval.baselines.mine_transforms import TransformVocabulary
from sarsmith_eval.baselines.rules import generate
from sarsmith_eval.adapters.sequence_based import Mol2MolAdapter
from sarsmith_eval.generation.interface import GenerationQuery,Mode
from sarsmith_eval.splits.sarsmith12k import digest
root=Path.home()/'Documents/SARsmith/final'
def run(name,official=False):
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
 output.mkdir(mode=0o700,exist_ok=True,parents=True)
 lock=(output/'worker.lock').open('a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for x in map(json.loads,file.open()):
  q=x['query_id']
  dest=output/(q+'.json')
  if dest.exists():
   doc=json.loads(dest.read_text())
   assert len(doc['attempts'])==20 and all(r['query_id']==q and r['attempt_index']==i for i,r in enumerate(doc['attempts']))
   if official:assert doc['checkpoint']==identity
   continue
  start=time.monotonic()
  if name=='Mol2Mol':
   rows=engine.run(GenerationQuery(q,Mode.A,x['parent_smiles']),k=20,seed=20261222,condition_id='direct')
  else:rows=generate(engine,x['parent_smiles'],query_id=q,method=name+'_edit',k=20,seed=20261222)
  recs=[dataclasses.asdict(r) for r in rows]
  assert len(recs)==20 and all(r['query_id']==q and r['attempt_index']==i for i,r in enumerate(recs))
  tmp=dest.with_suffix('.tmp')
  tmp.write_text(json.dumps(dict(checkpoint=identity,attempts=recs,seconds=time.monotonic()-start)))
  tmp.replace(dest)
 print(name,len(list(output.glob('*.json'))),flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:] == ['--official'])
