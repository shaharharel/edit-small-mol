import json,hashlib
from pathlib import Path
from sarsmith_eval.baselines.mine_transforms import mine,TransformVocabulary
from sarsmith_eval.baselines.rules import generate
from sarsmith_eval.splits.historical_assignment import load_historical
if __name__=='__main__':
 d=Path.home()/'Documents/SARsmith/final'
 assignment=load_historical('data/covf_v93_panels_historical/SPLIT_ASSIGNMENT.json')['assignment']
 file=d/'production/Complete_train.jsonl'
 rows=[json.loads(l) for l in file.open()]
 assert len(rows)==9260 and all(assignment[r['paper_id']]=='train' for r in rows)
 p=d/'rules.json'
 if not p.exists():
  v=mine([dict(r,product_smiles=r['product']) for r in rows],partition='train',n_jobs=5)
  v.to_json(str(p)+'.tmp')
  Path(str(p)+'.tmp').rename(p)
 v=TransformVocabulary.from_json(str(p))
 for arm in ['frequent_edit','random_edit']:
  for line in (d/'validation_inputs.jsonl').open():
   x=json.loads(line)
   args=(v,x['parent_smiles'])
   kws=dict(query_id=x['query_id'],method=arm)
   a=generate(*args,**kws,k=20)
   assert len(a)==20 and a[:5]==generate(*args,**kws,k=5)
  print(arm,len(v),hashlib.sha256(file.read_bytes()).hexdigest(),flush=True)
