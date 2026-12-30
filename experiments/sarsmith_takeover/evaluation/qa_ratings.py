"""Read two completed review forms. No API or model calls."""
import pandas as pd,numpy as np,json
from pathlib import Path
from sklearn.metrics import cohen_kappa_score
from paper_clustered_uncertainty import clustered_ci_columns
qa=Path.home()/'Documents/SARsmith/ScientificQA'
dims=list(json.load(open(qa/'rubrics.json')))
def responses(file):
 res=[]
 for name,g in pd.read_excel(file,sheet_name=None,keep_default_na=False).items():
  if name=='Anchors':continue
  for row in g.to_dict('records'):
   for dim in dims:
    if dim not in row or str(row[dim])=='':continue
    assert str(row[dim]) in ['0','1','2','3','4','IE','NA']
    if dim not in (dims[-2],) and dim not in row['dimensions']:raise ValueError((row['id'],dim))
    if name=='Reference round' and str(row[dim]).isdigit():
     assert 1<=int(row['Pair index'])<=len(json.loads(row['refs']))
    res.append([row['id'],row.get('slot',''),dim,row[dim]])
 t=pd.DataFrame(res,columns=['id','slot','metric','rating'])
 if t.empty:raise ValueError('No completed reviews')
 return t.merge(pd.read_csv(qa/'PRIVATE-key.csv'),on='id',validate='m:1')
def compare(one,two):
 a,b=map(responses,[one,two]);w=a.merge(b[['id','slot','metric','rating']],on=['id','slot','metric'],suffixes=['_1','_2'],how='outer',validate='1:1')
 rows=[]
 for k,g in w.groupby('metric'):
  good=g[['rating_1','rating_2']].apply(pd.to_numeric,errors='coerce').dropna()
  if len(good)<2:continue
  x,y=good.values.T
  rows.append([k,len(g),len(x),np.mean(x==y),np.mean(abs(x-y)<=1),np.mean(abs(x-y)),cohen_kappa_score(x,y,weights='quadratic',labels=range(5))])
 pd.DataFrame(rows,columns='metric total rated exact within_one mae weighted_kappa'.split()).to_csv(qa/'agreement_results.csv',index=False)
 for j,u in enumerate([a,b],1):
  u['score']=pd.to_numeric(u.rating,errors='coerce')
  ctrl=u[u.method=='control'].pivot_table(index=['group','metric'],columns='control',values='score')
  for arm in ('verbose','duplicate','generic','shuffled H','shuffled S','mismatched product','contradiction'):
   if arm in ctrl and 'paraphrase' in ctrl:ctrl[arm+' delta']=ctrl[arm]-ctrl['paraphrase']
  ctrl.to_csv(qa/f'control_results_{j}.csv')
  data=u[u.method!='control'].groupby(['metric','query','paper','method','plan']).score.mean().groupby(level=[0,1,2,3]).mean().unstack()
  rows=[]
  for metric,part in data.groupby(level=0):
   if not {'M3','M5'}<=set(part):continue
   part=part[['M3','M5']].dropna()
   if len(part):
    v=clustered_ci_columns(part.index.get_level_values('paper').tolist(),(part.M5-part.M3).to_numpy()[:,None],n_boot=10000,seed=20261227)[0]
    rows.append([metric,len(part),part.M3.mean(),part.M5.mean(),*v])
  pd.DataFrame(rows,columns='metric queries M3 M5 delta low high'.split()).to_csv(qa/f'judged_{j}.csv',index=False)
if __name__=='__main__':
 import sys
 compare(*sys.argv[1:])
