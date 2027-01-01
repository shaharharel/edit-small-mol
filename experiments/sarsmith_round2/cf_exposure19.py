"""Read-only production exposure from logged train events and frozen pair table."""
from wave_watch import BASE
from edit_pairs17 import motifs
from sarsmith_model.round2 import norm
from itertools import combinations
import pandas as pd,json,numpy as np
from functools import lru_cache
from collections import Counter
from pathlib import Path
import math
X=BASE/'expansion17'
get=lru_cache(None)(motifs)
d=pd.read_parquet(BASE.parent/'dataset/train.parquet')
assert set(d.partition)=={'train'}
d['tx']=list(zip(d.canonX,d.canonY))
rows=[]
def add(label,z,n=None):
 rows.append(dict(stage=label,records=len(z),publications=z.paper_id.nunique(),parents=z.canonX.nunique(),transformations=z.tx.nunique(),unordered_pairs=n))
add('all training',d)
d=d[d.eligible].copy()
add('eligible',d)
for f in 'GHS':d[f.lower()]=d[f].map(norm)
d=d.set_index('pair_uid',drop=False)
def counts(z):
 return int(sum(math.comb(i,2) for i in z.groupby('paper_id').size()))
c=d[d[list('XGHSY')].ne('').all(axis=1)].copy()
add('all fields; within-paper pairs',c,counts(c))
c=c[[bool(get(y)-get(x)) for x,y in c.tx]]
add('new tracked motif',c,counts(c))
a=json.load(open(X/'pairs/reciprocal.audit.json'))
assert counts(c)==a['considered']
p=pd.read_json(X/'pairs/reciprocal.jsonl',lines=True,dtype={'anchor':str,'donor':str,'block':str})
assert len(p)==2*(a['C1_doublets']+a['C2_doublets'])
ex=[];ev=[];exposure=[]
for (arm,held),r in p.groupby(['arm','heldout']):
 z=d.loc[r.anchor]
 assert z.tx.nunique()==len(z)
 add(arm+(' held' if held else ' train'),z,len(z)//2)
 if held:continue
 events=[e for e in map(json.loads,(X/(arm+'.production.jsonl')).open()) if e['event']=='train']
 assert len(events)==len(set(e['step'] for e in events))
 active=Counter();freq=Counter()
 for e in events:
  u=e.get('paired')
  if not u:continue
  assert u['anchor'] in set(r.anchor)
  freq[u['anchor']]+=1
  if u['active']:active[u['anchor']]+=1
  ev.append(dict(arm=arm,step=e['step'],epoch=e['epoch'],**u))
 ex.append(dict(arm=arm,step=max(e['step'] for e in events),updates=len(events),paired=sum(freq.values()),unique=len(freq),active=sum(active.values()),active_unique=len(active),papers=d.loc[list(freq)].paper_id.nunique(),active_papers=d.loc[list(active)].paper_id.nunique(),repeated_draws=sum(freq.values())-len(freq),max_repeats=max(freq.values()),active_fraction=sum(active.values())/sum(freq.values())))
 exposure.extend(dict(arm=arm,anchor=k,paper=d.loc[k].paper_id,draws=freq[k],active=active[k]) for k in r.anchor)
sw=pd.read_csv(X/'NativeSwaps.csv',dtype=str).fillna('')
x=d.loc[sw.donor_uid].reset_index(drop=True);y=d.loc[sw.other_uid].reset_index(drop=True)
valid=x.Y.ne('')&y.Y.ne('')&x.canonY.ne('')&y.canonY.ne('')
nat=[]
for k,m in [('cross strategy',valid),('distinctive motif',valid & sw.missing.ne('')),('site-specific support',valid & sw.witness.ne('')),('explicit introduction',valid & sw.explicit.ne(''))]:
 u=sw[m];idx=set(u.donor_uid)|set(u.other_uid)
 nat.append(dict(group=k,directed=len(u),unordered=len({tuple(sorted(t)) for t in zip(u.donor_uid,u.other_uid)}),anchors=u.donor_uid.nunique(),records=len(idx),papers=u.paper.nunique(),parents=d.loc[list(idx)].canonX.nunique()))
groups=d[d[['canonX','g','h','s','canonY']].ne('').all(axis=1)].groupby(['canonX','g','h','s'])
multi=groups.canonY.nunique();multi=multi[multi>1]
pos=groups.size().loc[multi.index]
print('multi-positive contexts, rows, distinct context-products, product pairs',len(pos),pos.sum(),multi.sum(),sum(math.comb(i,2) for i in multi))
for table in [rows,ex,nat]:print(pd.DataFrame(table).to_string(index=False))
with pd.ExcelWriter(X/'Counterfactual19.xlsx') as w:
 for k,t in [('Eligibility',rows),('Pair filters',[a]),('Training',ex),('Anchor uses',exposure),('Margins',ev),('Natural swaps',nat),('Site witnesses',sw[sw.witness.ne('')]),('Multiple products',multi.reset_index()),('Opportunities',pd.read_csv(X/'Opportunities.csv'))]:
  pd.DataFrame(t).to_excel(w,sheet_name=k,index=False,freeze_panes=(1,1));w.sheets[k].set_column(0,18,20)
