from pathlib import Path
import json,pandas as pd
from sarsmith_eval.splits.sarsmith12k import *
from sarsmith_model.data.manifest import _h
from sarsmith_model.data.panels import write_records_jsonl
root=Path.home()/'Documents/SARsmith/final/extended'
root.mkdir(exist_ok=True,mode=0o700)
data=Path('data')
base=data/'covf_v93_panels_uncapped/pair_level'
safe=data/'covf_v93_panels_historical_safe'
assert digest(base/'manifest.csv')==MANIFEST
x=pd.read_csv(base/'manifest.csv',dtype=str,keep_default_na=False)
x=x[x.population_proxy_filtered=='True'].copy()
x['source_split']=x.partition
x['partition']=x.paper_id.map(load_historical(str(data/'covf_v93_panels_historical/SPLIT_ASSIGNMENT.json'))['assignment'])
assert x.partition.isin(EXPECTED).all() and x.pair_uid.is_unique
frames=[]
for f in sorted((data/'v93_recovered_episodes').glob('*_pairs.parquet')):
 p=pd.read_parquet(f,columns=['pair_uid','episode_uid','parent_smiles','product_smiles'])
 e=pd.read_parquet(str(f).replace('_pairs.parquet','_episodes.parquet'),columns=['episode_uid','objective','hypothesis_text','strategy'])
 frames.append(p.merge(e,on='episode_uid',validate='m:1'))
y=pd.concat(frames).rename(columns={'hypothesis_text':'hypothesis'})
z=x.merge(y,on=['pair_uid','episode_uid'],validate='1:1')
assert len(x)==len(z)
for k in ['parent','product','objective','hypothesis','strategy']:
 c=k+'_smiles' if k in ('parent','product') else k
 z[c]=z[c].fillna('').str.strip()
 bad=z[c].map(_h)!=z[k+'_hash']
 print(k,bad.sum(),flush=True)
 assert not bad.any()
def ids(p):return {json.loads(s)['pair_uid'] for s in p.open()}
quar={r['pair_uid'] for r in json.load(open(base/'matched_core_train_v1.peptide_quarantine.json'))['caught']}
summary={}
for name,cols in dict(H=['hypothesis'],HS=['hypothesis','strategy'],Complete=['hypothesis','strategy','product_smiles'],XY=['product_smiles']).items():
 t=z[z[['parent_smiles','objective']+cols].ne('').all(axis=1)]
 for split in EXPECTED:
  a=t[t.partition==split].sort_values('pair_uid')
  if name=='Complete':
   assert set(a.pair_uid)==set(pd.read_csv(root.parents[1]/'Research_20261228'/VERSION/(split+'_manifest.csv'),dtype=str).pair_uid)
  key=name+'_'+split
  a[FIELDS+['partition']].to_csv(root/(key+'.csv'),index=False)
  summary[key]=dict(rows=len(a),**{k:a[k].replace('',None).nunique() for k in ['paper_id','hypothesis','strategy','parent_smiles','product_smiles','prompt_group_M2','prompt_group_M3M']})
  print(key,len(a),len(set(a.pair_uid)&quar),flush=True)
  if split=='test' or name=='XY':continue
  if split=='train':
   if name in ('H','Complete'):
    prefix='m5h_train_v1' if name=='H' else 'matched_core_train_v2_scoped'
    old=ids(safe/(prefix+'__HISTORICAL_SAFE.jsonl'))
    print('old outside',len(old-set(a.pair_uid)),a[~a.pair_uid.isin(old)].groupby(['source_split',a.pair_uid.isin(quar)]).size().to_dict())
   write_records_jsonl(a,a.sample(64,random_state=20261222).index,str(root/(name+'_diag.jsonl')),extra=['partition'])
  write_records_jsonl(a,a.index,str(root/(key+'.jsonl')),extra=['partition'])
(root/'inventory.json').write_text(json.dumps(summary,indent=2))
(root/'SHA256SUMS').write_text(''.join(digest(f)+'  '+f.name+'\n' for f in sorted(root.iterdir()) if f.name!='SHA256SUMS'))
