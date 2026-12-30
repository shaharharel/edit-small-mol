from scaffold_qa import *
from paper_clustered_uncertainty import clustered_ci_columns
import numpy as np,itertools
df=pd.read_json(qa/'prefix.jsonl',lines=True)
assert not df.duplicated(['model','query','definition','budget','K']).any()
standard=pd.read_json(F/'query_metrics.jsonl',lines=True)
standard=standard[standard.model.isin(df.model.unique())]
assert not set(df[df.model=='Mol2Mol']['query'])-clean
quality=[k for k in standard.select_dtypes('number') if k not in df and k not in ['peak_bytes']]
df=df.merge(standard[['model','query','K']+quality],on=['model','query','K'],how='left',validate='m:1')
df.loc[df.budget=='unique',quality]=np.nan
metrics=['alt_scaf_hit','alt_scaf_recall','alt_hit_D','alt_recall_D','alt_hit_E','alt_recall_E','alt_hit_P','alt_recall_P','hit_D','hit_E','hit_P','any_scaffold','generated','precision','published']
def subsets(t):
 return [('Full',t),('Eligible',t[t.group.isin(['exclusive','mixed'])]),('Exclusive',t[t.group=='exclusive']),('Retained',t[t.group=='retained'])]
def table(t):
 out=[]
 for pop,g in subsets(t):
  for (m,k),a in g.groupby(['model','K']):
   v=dict(model=m,population=pop,K=k,n=len(a),papers=a.paper.nunique(),distinct=len(set().union(*map(set,a.matched))),pooled_precision=a.published.sum()/a.generated.sum() if a.generated.sum() else None)
   v.update(a[metrics+quality].mean().to_dict())
   for key in metrics:
    v[key+'_n']=a[key].count()
    if 'hit' in key:v[key+'_count']=a[key].sum()
   out.append(v)
 return pd.DataFrame(out)
tabs=[]
for (definition,mode),g in df.groupby(['definition','budget']):
 t=table(g);t['definition']=definition;t['budget']=mode;tabs.append(t)
pd.concat(tabs).to_csv(qa/'scaffold.csv',index=False)
rows=[]
for (definition,mode),g in df[df.model!='Mol2Mol'].groupby(['definition','budget']):
 for pop,t in subsets(g):
  if definition!='Murcko' and pop!='Eligible':continue
  for l,r in [('M5','M0-Y'),('M3','M0-Y'),('M5','M3'),('M5','M1'),('M3','M1')]:
   if r not in set(t.model):continue
   x,y=[t[t.model==m].set_index(['query','K'])[metrics] for m in (l,r)]
   xx,yy=x.align(y,join='inner')
   for k in [1,2,5,10,20]:
    if k not in set(xx.index.get_level_values(1)):continue
    a,b=xx.xs(k,level=1),yy.xs(k,level=1)
    for j in (metrics[:12] if definition=='Murcko' else ['alt_scaf_hit','alt_scaf_recall','alt_hit_D']):
     mask=a[j].notna()&b[j].notna()
     u,v=a.loc[mask,j],b.loc[mask,j]
     if not len(u):continue
     ids=[refs[q]['paper'] for q in u.index]
     rows.append(dict(definition=definition,budget=mode,population=pop,A=l,B=r,K=k,metric=j,n=len(u),papers=len(set(ids)),A_mean=u.mean(),B_mean=v.mean(),wins=sum(u>v),losses=sum(v>u),ties=sum(u==v),both_positive=sum((u>0)&(v>0)),delta=(u-v).mean(),_key=tuple(u.index),_values=(u-v).values))
out=pd.DataFrame(rows)
for key,idx in out.groupby('_key',sort=False).groups.items():
 ids=[refs[q]['paper'] for q in key]
 estimates=clustered_ci_columns(ids,np.stack(out.loc[idx,'_values'],axis=1),n_boot=10000,seed=20261227)
 out.loc[idx,['low','high']]=np.array(estimates)[:,1:]
out.drop(columns=['_key','_values']).to_csv(qa/'paired.csv',index=False)
