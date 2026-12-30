from meeting_snapshot import *
import pandas as pd
from paper_clustered_uncertainty import clustered_ci_columns
from sarsmith_eval.splits.sarsmith12k import validate_campaign
base=R/'SARsmith-12K-v1'
validate_campaign(json.loads((base/'campaign.json').read_text()))
pairs=pd.read_csv(base/'test_manifest.csv',dtype=str)[['prompt_group_M2','paper_id']].drop_duplicates()
assert len(pairs)==pairs.prompt_group_M2.nunique()==520 and pairs.paper_id.nunique()==190
pub=dict(pairs.values)
df=pd.read_json(F/'query_metrics.jsonl',lines=True)
assert set(df['query'])==set(pub)
df['paper']=df['query'].map(pub)
print(df.groupby('model').paper.nunique())
a,b=pd.read_excel(F/'official.xlsx',sheet_name=None).values()
for (l,r),g in b.groupby(['left','right']):
 x,y=[df[df.model==m].set_index(['query','K']).sort_index() for m in (l,r)]
 assert x.index.equals(y.index) and x.index.is_unique
 cols=list(g.metric.unique());v=(x[cols]-y[cols]).unstack()
 assert len(v)==520 and not v.isna().any().any()
 for (metric,k),(avg,lo,hi) in zip(v.columns,clustered_ci_columns([pub[q] for q in v.index],v.values,n_boot=10000,seed=20261227)):
  idx=g[(g.K==k)&(g.metric==metric)].index
  assert len(idx)==1 and abs(b.loc[idx[0],'delta']-avg)<1e-7
  b.loc[idx,['low','high']]=[lo,hi]
b['publications']=190;b['replicates']=10000
out=F.parent/'Full520'/'Verified.xlsx'
with pd.ExcelWriter(out,engine='xlsxwriter') as w:
 for title,t in [('K20',a[a.K==20]),('All prefixes',a),('Paired 95 CI',b),('Publication assignments',pairs)]:
  t.to_excel(w,sheet_name=title,index=False);s=w.sheets[title];s.freeze_panes(1,2);s.autofilter(0,0,len(t),len(t.columns)-1)
  for j,col in enumerate(t):s.set_column(j,j,max(len(col)+4,17 if title!='Publication assignments' else 38))
print(pd.read_excel(out,sheet_name=2).query("K==20 and left=='M5' and right=='M3' and metric=='hit_D'"))
