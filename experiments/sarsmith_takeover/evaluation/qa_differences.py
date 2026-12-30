from scaffold_qa import *
import numpy as np
from paper_clustered_uncertainty import clustered_ci_columns
a=pd.read_json(qa/'prefix.jsonl',lines=True)
a=a[(a.definition=='Murcko') & a.model.isin(['M3','M5','M1','M0-Y'])].copy()
out=[];pairs=[];attr=[]
fields=['hit_D','hit_E','hit_P','any_scaffold','alt_scaf_hit']
meta=pd.read_csv(qa/'objective.csv').set_index('query')
qual=pd.read_json(F/'query_metrics.jsonl',lines=True)
for x,y in [('M3','M0-Y'),('M5','M0-Y'),('M5','M3'),('M3','M1'),('M5','M1')]:
 if y not in set(a.model):continue
 for name,z in [('full',a),('eligible',a[a.group!='retained'])]:
  def get(m,b,k):return z[(z.model==m)&(z.budget==b)&(z.K==k)].set_index('query')[fields].sort_index()
  for k in (1,2,5,10,20):
   u,v=get(x,'unique',k),get(y,'unique',k)
   w,h=get(x,'slots',k),get(y,'slots',k)
   ids=u.index.intersection(v.index)
   for col in fields:
    d=w[col]-h[col]
    out.append([x,y,name,k,col,len(w),len(u),len(v),len(ids),d.mean(),d.loc[ids].mean(),(u.loc[ids,col]-v.loc[ids,col]).mean(),(get(x,'slots',20).loc[ids,col]-get(y,'slots',20).loc[ids,col]).mean()])
   if name!='full':continue
   delta=(w-h).join(meta)
   tr=qual[qual.K==k].pivot(index='query',columns='model',values='truncated')
   delta['trunc_pair']=(tr[x]>0).astype(int)*2+(tr[y]>0).astype(int)
   for feature in ['length','size','change','magnitude','specificity','category','similarity','multiplicity','trunc_pair']:
    for val,g in delta.groupby(feature):
     for col in fields:pairs.append([x,y,k,col,feature,val,len(g),g.paper.nunique(),sum(g[col]>0),sum(g[col]<0),sum(g[col]==0),g[col].mean()])
   if k==20:
    for col in fields:
     for q in delta.index[delta[col]!=0]:
      m=x if delta.loc[q,col]==1 else y
      attr.append([x,y,q,refs[q]['paper'],col,m,qmap[q]['goal_text'],refs[q]['parent']])
pd.DataFrame(out,columns='A B panel K outcome eligible A_reach B_reach both_reach slot_delta_full slot_delta_matched unique_delta_matched K20_delta_matched'.split()).to_csv(qa/'budget.csv',index=False)
pd.DataFrame(pairs,columns='A B K metric feature level queries papers wins losses ties delta'.split()).to_csv(qa/'error_strata.csv',index=False)
pd.DataFrame(attr,columns='A B query paper metric winner goal parent'.split()).to_csv(qa/'errors.csv',index=False)
