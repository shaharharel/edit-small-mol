"""Audit only. Does not load prompts, model predictions or reasoning."""
from register import *
import pandas as pd
from rdkit import RDLogger
from sarsmith_eval.splits.sarsmith12k import VERSION,validate_campaign
from sarsmith_eval.references.build import benchmark_exposure_universes
from exposure_overlap import canon
import functools
RDLogger.DisableLog('rdApp.*')
canon=functools.lru_cache(None)(canon)
def refs12(split="test"):
 if split not in ("validation","test"):raise ValueError(split)
 n,k=(1124,308) if split=="validation" else (1967,520)
 cfg=json.loads((R/VERSION/'campaign.json').read_text());validate_campaign(cfg)
 f=R/VERSION/(split+'_manifest.csv')
 assert sha(f)==cfg['partitions'][split]['sha256']
 m=pd.read_csv(f,dtype=str).set_index('pair_uid')
 assert m.index.is_unique
 q=set(sum(json.loads(Path('data/covf_v93_panels/QUARANTINE.json').read_text())['quarantined_pair_uids'].values(),[]))
 v=[];pairs=[]
 for path in Path('data/v93_recovered_episodes').glob('*pairs.parquet'):
  df=pd.read_parquet(path,columns='paper_id episode_uid pair_uid parent_smiles product_smiles structures_resolved null_edit'.split(),filters=[('paper_id','in',list(set(m.paper_id)))])
  for x in df.itertuples():
   if str(x.structures_resolved)!='1' or str(x.null_edit)!='0' or x.pair_uid in q:continue
   if not isinstance(x.product_smiles,str):continue
   y=canon(x.product_smiles)
   if not y:continue
   row=dict(pair_uid=x.pair_uid,episode_uid=x.episode_uid,paper_id=x.paper_id,product_key=y)
   v.append(row)
   if x.pair_uid in m.index:
    z=m.loc[x.pair_uid]
    assert z.paper_id==x.paper_id and z.episode_uid==x.episode_uid
    pairs.append(dict(row,parent_key=canon(x.parent_smiles),prompt_group_M2=z.prompt_group_M2))
 assert len(pairs)==n and len({r['pair_uid'] for r in pairs})==n
 out=benchmark_exposure_universes(pairs,v)
 assert len(out)==k
 # A reference assembled from several episodes may omit scalar metadata.
 # Recover only a unique publication anchored by the frozen complete pairs.
 source=m.groupby('prompt_group_M2').paper_id.agg(set)
 if set(source.index)!=set(out) or any(len(ids)!=1 for ids in source):
  raise ValueError("ambiguous publication cluster")
 for uid,ref in out.items():
  paper=next(iter(source[uid]))
  if ref.paper_id and ref.paper_id!=paper:raise ValueError('reference publication mismatch')
  ref.paper_id=paper
 if len({r.paper_id for r in out.values()})!=cfg['partitions'][split]['papers']:raise ValueError("publication census")
 return out
if __name__=='__main__':
 x=refs12()
 print('Audit universe totals only',len(x),{l:sum(len(getattr(z,l)) for z in x.values()) for l in 'DEP'})
