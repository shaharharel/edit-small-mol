from pathlib import Path
import pandas as pd,json,hashlib
from sarsmith_eval.splits.sarsmith12k import VERSION,validate_campaign,digest
from sarsmith_model.data.manifest import _h
from sarsmith_model.sampling import prompt_group_key
from sarsmith_model.tasks import Record
root=Path.home()/'Documents/SARsmith'
bench=root/'Research_20261228'/VERSION
cfg=json.loads((bench/'campaign.json').read_text())
validate_campaign(cfg)
assert digest(bench/'sealed_clean_ids.txt')==cfg['mask_sha256'] and cfg['populations']['Test-Clean']==428
for split in ['validation','test']:
 path=bench/(split+'_manifest.csv')
 assert digest(path)==cfg['partitions'][split]['sha256']
 x=pd.read_csv(path,dtype=str)
 out={}
 for p in Path('data/v93_recovered_episodes').glob('*_pairs.parquet'):
  pairs=pd.read_parquet(p,columns=['pair_uid','episode_uid','parent_smiles'])
  ep=pd.read_parquet(str(p).replace('_pairs','_episodes'),columns=['episode_uid','objective'])
  for r in x.merge(pairs,on=['pair_uid','episode_uid']).merge(ep,on='episode_uid').itertuples():
   parent,goal=r.parent_smiles.strip(),r.objective.strip()
   assert _h(parent)==r.parent_hash and _h(goal)==r.objective_hash
   key=prompt_group_key(Record(parent_smiles=parent,objective=goal),'M2')
   assert key==r.prompt_group_M2
   q=dict(query_id=key,parent_smiles=parent,goal_text=goal)
   assert out.setdefault(key,q)==q
 assert len(out)==cfg['partitions'][split]['queries']
 f=root/'final'/(split+'_XG.jsonl')
 content=''.join(json.dumps(out[k],sort_keys=True)+'\n' for k in sorted(out))
 if f.exists():assert f.read_text()==content
 else:f.write_text(content);f.chmod(0o600)
 print(split,len(out),digest(f))
