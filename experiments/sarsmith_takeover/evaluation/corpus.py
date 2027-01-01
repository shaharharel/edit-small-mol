from exposure12k import *
from sarsmith_eval.audit.corpus import audit_universes
from sarsmith_eval.baselines.mine_transforms import single_cut_index,single_cut_edits
from multiprocessing import Pool
from collections import Counter
from exposure_overlap import classify
import os
def worker(raw):
 y=canon(raw)
 if not y:raise ValueError('Unresolved corpus SMILES')
 return y,single_cut_index(y)
def go(split='test'):
 assert split in ('validation','test')
 os.umask(0o077)
 src=C/'train6319821.csv'
 assert src.stat().st_size>100000000
 df=pd.read_csv(src,usecols=['Source_Mol','Target_Mol'],dtype=str,keep_default_na=False)
 assert len(df)==2287588
 raw=sorted(set(df.Source_Mol)|set(df.Target_Mol))
 print(len(df),'rows',len(raw),'molecules')
 tr={};idx={}
 with Pool(4 if split=="validation" else 8) as pool:
  for n,(s,(y,x)) in enumerate(zip(raw,pool.imap(worker,raw,chunksize=100)),1):
   tr[s]=y;idx[y]=x
   if n%50000==0:print(n,'structures')
 pairs=set();edits=set()
 for a,b in zip(df.Source_Mol,df.Target_Mol):
  p,y=tr[a],tr[b]
  pairs.add((p,y));edits.update(single_cut_edits(idx[p],idx[y]))
 molecules=set(idx)
 historical=json.loads((B/'E2DEV_EXPOSURE_REFERENCE_LEVEL.json').read_text())['per_query']
 checks=Counter()
 for v in historical.values():
  for y in v['references']:
   found=(v['parent_canonical'],y['reference_canonical']) in pairs
   checks[found]+=1
   assert found==y['exposed']
 assert checks[True]==139 and sum(checks.values())==1379
 refs=refs12(split)
 for r in refs.values():
  for x in {r.parent_key}|r.D|r.E|r.P:
   if x not in idx:idx[x]=single_cut_index(x)
 report,clean=audit_universes(refs,pairs,molecules,idx,edits)
 out=R/VERSION if split=='test' else R.parent/'round2/wave1/baselines-validation'
 out.mkdir(exist_ok=True,parents=True)
 mask=out/('sealed_clean_ids.txt' if split=='test' else 'validation_clean_ids.txt')
 blob=''.join(q+'\n' for q in sorted(clean))
 if mask.exists():assert mask.read_text()==blob
 else:mask.write_text(blob)
 mask.chmod(0o600)
 meta=dict(version=VERSION,universe=report,full=len(refs),clean=len(clean),mask_sha256=sha(mask),published_rows=len(df),unique_pairs=len(pairs),molecules=len(molecules),edit_labels=len(edits),historical_direct_reproduced=checks[True],csv_sha256=sha(src),archive_md5='9a578b3d92415428048e6689ed5acb81')
 (out/'exposure_totals.json').write_text(json.dumps(meta,indent=2))
 print(meta)
if __name__=='__main__':
 import sys
 go(*sys.argv[1:])
