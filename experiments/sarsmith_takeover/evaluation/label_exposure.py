"""Additional published transformation column audit, without using model outputs."""
from exposure12k import *
from sarsmith_eval.baselines.mine_transforms import single_cut_index,single_cut_edits
from collections import Counter
@functools.lru_cache(None)
def hcore(x):
 return canon(x.replace('[*:1]','[H]'))
@functools.lru_cache(None)
def cuts(x):return single_cut_index(x)
def changes(p,y):
 a,b=cuts(p),cuts(y)
 out=single_cut_edits(a,b)
 for core,side in a.items():
  if hcore(core)==y:out.add((side,H))
 for core,side in b.items():
  if hcore(core)==p:out.add((H,side))
 return out
H=canon('[*:1][H]')
if __name__=='__main__':
 data=pd.read_csv(C/'train6319821.csv',usecols=['Transformation'],keep_default_na=False)['Transformation']
 assert len(data)==2287588
 labels={tuple(canon(s) for s in t.split('>>')) for t in data.unique()}
 n_invalid=sum(None in tag for tag in labels)
 labels={tag for tag in labels if len(tag)==2 and None not in tag}
 print('canonical edit labels',len(labels),'unresolved label keys',n_invalid)
 refs=refs12();rows=[]
 for l in 'DEP':
  n=eligible=hit=eq=hq=0
  for v in refs.values():
   p=v.parent_key;valid=found=False
   for y in getattr(v,l):
    n+=1;edits=changes(p,y)
    eligible+=bool(edits);hit+=bool(edits&labels)
    valid|=bool(edits);found|=bool(edits&labels)
   eq+=valid;hq+=found
  rows.append([l,n,eligible,hit,eq,hq,len(labels)])
 print(rows)
 (R/VERSION/'published_edits.json').write_text(json.dumps(rows))
