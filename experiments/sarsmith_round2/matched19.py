"""Provisional complete-case validation comparisons. Never promote partial gates."""
import json
import pandas as pd
from wave_watch import BASE
from paper_clustered_uncertainty import clustered_ci_columns

def refresh():
    inv=pd.read_csv(BASE/'validation20v2/predictions.csv')
    frames={}
    for arm,g in inv.groupby('arm'):
        assert g.checkpoint.nunique()==1 and g['query'].is_unique
        rows=[]
        for r in g.itertuples():
            data=json.load(open(r.score))
            assert [x['K'] for x in data]==[1,2,5,10,20]
            assert all(x['query']==r.query and x['model']==arm and x['checkpoint']==r.checkpoint for x in data)
            rows.extend(data)
        frames[arm]=pd.DataFrame(rows).set_index(['query','K']).sort_index()
    stats=[]
    for a,b in [('B1','A4'),('B2','A4'),('B3','A5'),('B4','A5'),('A6','A5'),('A6','A1'),('A4','A1'),('A5','A1'),('A2','A4')]:
        if a not in frames or b not in frames:continue
        x,y=frames[a].align(frames[b],join='inner')
        assert x.paper.equals(y.paper)
        for col in ['hit_D','hit_E','hit_P','novel_scaffold','valid','yield_nonparent']:
            u,v=[f[col].unstack().astype(float) for f in [x,y]]
            assert u.isna().equals(v.isna())
            u,v=u.dropna(),v.dropna()
            papers=x.xs(20,level='K').loc[u.index,'paper']
            if papers.nunique()<2:continue
            ci=clustered_ci_columns(papers.tolist(),(u-v).values,n_boot=10000)
            for k,(diff,lo,hi) in zip(u.columns,ci):
                stats.append(dict(first=a,second=b,metric=col,K=k,n=len(u),papers=papers.nunique(),left=u[k].mean(),right=v[k].mean(),diff=diff,low=lo,high=hi,exploratory=True))
    pd.DataFrame(stats).to_csv(BASE/'Matched19.csv',index=False)
if __name__=='__main__':refresh()
