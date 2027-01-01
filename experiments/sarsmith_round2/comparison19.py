"""Extend matched19 with full metric sheets for validation only, retaining A2 warnings."""
from matched19 import BASE, clustered_ci_columns, pd, json
import numpy as np
from pathlib import Path
import hashlib

def build():
    inv=pd.read_csv(BASE/'validation20v2/predictions.csv')
    assert not inv.duplicated(['arm','query']).any()
    rows=[]
    for r in inv.itertuples():
        data=json.load(open(r.score))
        assert r.slots==20 and [x['K'] for x in data]==[1,2,5,10,20]
        assert all((x['query'],x['model'],x['checkpoint'])==(r.query,r.arm,r.checkpoint) for x in data)
        rows.extend(data)
    df=pd.DataFrame(rows)
    key=['model','K']
    nums=df.select_dtypes('number').columns.drop('K')
    g=df.groupby(key)
    means=g[nums].mean()
    means.insert(0,'queries',g['query'].nunique())
    means.insert(1,'publications',g.paper.nunique())
    means=means.reset_index()
    final=means[means.K==20].copy()
    final['status']=np.select([final.model=='A2',final.queries<308],['Truncation gate failed','Partial'],default='Complete')
    cols='model status queries publications hit_D hit_E hit_P novel_scaffold exact_change valid yield_nonparent diversity'.split()
    print(final[cols].round(4).to_string(index=False))
    frames={n:a.set_index(['query','K']).sort_index() for n,a in df.groupby('model')}
    common=set(frames['A1'].index)
    assert all(set(x.index)==common for x in frames.values() if len(x)==1540)
    stats=[]
    for a,b in [('B1','A4'),('B2','A4'),('B3','A5'),('B3','A4'),('B4','A5'),('A6','A5'),('A6','A1'),('A4','A1'),('A5','A1'),('A2','A4')]:
        if a not in frames or b not in frames:continue
        x,y=frames[a].align(frames[b],join='inner')
        assert x.paper.equals(y.paper)
        for col in 'hit_D hit_E hit_P novel_scaffold exact_change alternative_scaffold_recall valid yield_nonparent diversity'.split():
            u,v=[f[col].unstack().astype(float) for f in (x,y)]
            ids=u.dropna().index.intersection(v.dropna().index)
            u,v=u.loc[ids],v.loc[ids]
            papers=x.xs(20,level='K').loc[ids,'paper']
            if papers.nunique()<2:continue
            for k,(diff,lo,hi) in zip(u.columns,clustered_ci_columns(papers.tolist(),(u-v).values,n_boot=10000)):
                stats.append(dict(first=a,second=b,metric=col,K=k,n=len(u),papers=papers.nunique(),left=u[k].mean(),right=v[k].mean(),diff=diff,low=lo,high=hi,exploratory=True))
    paired=pd.DataFrame(stats)
    paired.to_csv(BASE/'Matched19-update.csv',index=False)
    print(paired.query('K==20 and first.str.startswith("B") and metric=="hit_D"',engine='python').round(4).to_string(index=False))
    tabs={'K20':final[cols],'All metrics':means,'Denominators':g[nums].count().reset_index(),'Sums':g[nums].sum(min_count=1).reset_index(),'Paired':paired,'Provenance':inv}
    for sheet in ('Registry','Length audit','Protocol'):
        tabs[sheet]=pd.read_excel(BASE/'Validation.xlsx',sheet)
    path=BASE/'Comparison19.tmp.xlsx'
    with pd.ExcelWriter(path,engine='xlsxwriter',engine_kwargs={'options':{'strings_to_urls':False}}) as w:
        header=w.book.add_format({'bold':True,'font_color':'white','bg_color':'#203D55'})
        fmt=w.book.add_format({'num_format':'0.0000'})
        for name,t in tabs.items():
            t.to_excel(w,sheet_name=name,index=False)
            sh=w.sheets[name];sh.freeze_panes(1,1);sh.autofilter(0,0,len(t),len(t.columns)-1)
            for j,c in enumerate(t.columns):
                sh.set_column(j,j,min(80,max(len(str(c))+3,18 if name!='Protocol' else 75)),fmt if t[c].dtype.kind=='f' else None)
                sh.write(0,j,c,header)
    path.replace(BASE/'Comparison19.xlsx')
if __name__=='__main__':build()
