"""Complete validation arms only. Failed gates remain labelled throughout."""
import json,os,time,itertools,traceback
import pandas as pd,numpy as np
from wave_watch import BASE
from paper_clustered_uncertainty import clustered_ci_columns
from collections import defaultdict

def refresh():
    w=BASE
    inv=pd.read_csv(w/'validation20v2/predictions.csv')
    gates=pd.read_excel(w/'Validation.xlsx',sheet_name='Registry').set_index('model')
    records=[];files=[]
    for arm,g in inv.groupby('arm'):
        if len(g)!=308 or arm not in gates.index or pd.isna(gates.loc[arm,'qualified']):continue
        assert g['query'].nunique()==308 and g.checkpoint.nunique()==1
        for f in g.itertuples():
            rows=json.load(open(f.score))
            assert [x['K'] for x in rows]==[1,2,5,10,20]
            for x in rows:
                assert x['query']==f.query and x['model']==arm and x['checkpoint']==f.checkpoint
                x['gate']='Qualified' if gates.loc[arm,'qualified'] else 'Failed • exploratory'
                for k,n in x.pop('status_counts').items():x['status_'+k]=n
                records.append(x)
        files.append(g)
    df=pd.DataFrame(records)
    keys=['model','gate','K']
    labels=df.set_index('model').gate.to_dict()
    for k in df.filter(regex='^status_'):df[k]=df[k].fillna(0)
    numeric=[n for n in df.select_dtypes(include='number') if n!='K']
    for c in df.select_dtypes(include='bool'):
        df[c]=df[c].astype(float);numeric.append(c)
    metrics=['hit_D','hit_E','hit_P','novel_scaffold','alternative_scaffold_recall','exact_change','exact_change_recall','valid','yield_nonparent','diversity','compliant_fraction']
    grp=df.groupby(keys)
    means=grp[numeric].mean().reset_index()
    assert set(grp.size())=={308} and set(grp.paper.nunique())=={112}
    assert set(grp.novel_scaffold.count())=={205}
    diffs=[]
    for a,b in itertools.combinations(sorted(labels),2):
        jobs=defaultdict(list)
        for k in (1,2,5,10,20):
            x,y=[df[(df.model==m)&(df.K==k)].set_index('query').sort_index() for m in (b,a)]
            assert x.paper.equals(y.paper)
            for c in numeric:
                d=(x[c]-y[c]).dropna()
                if len(d)<2:continue
                jobs[tuple(d.index)].append((k,c,d.values))
        for ids,cols in jobs.items():
            papers=x.loc[list(ids),'paper'].tolist()
            if len(set(papers))<2:continue
            ci=clustered_ci_columns(papers,np.column_stack([v for _,_,v in cols]),n_boot=10000)
            for (k,c,v),(est,lo,hi) in zip(cols,ci):
                diffs.append(dict(comparison=b+' minus '+a,gate='Exploratory' if 'Failed' in labels[a]+labels[b] else 'Qualified',K=k,metric=c,queries=len(ids),papers=len(set(papers)),difference=est,low95=lo,high95=hi,positive=int((v>0).sum()),negative=int((v<0).sum()),ties=int((v==0).sum())))
    paired=pd.DataFrame(diffs)
    sheets={'K20':means.loc[means.K==20,keys+metrics],'Recovery curves':means[keys+metrics],'Paired main':paired[paired.metric.isin(metrics)],'All metrics':means,'Denominators':grp[numeric].count().reset_index(),'Sums':grp[numeric].sum(min_count=1).reset_index(),'All paired':paired,'Query values':df[keys+['query','paper']+numeric],'Provenance':pd.concat(files)}
    notes=['SARsmith-12K v1 validation • K=20 ordered prefixes • 308 queries • 112 publications • 1,124 records','A2 failed the 1% truncation gate. All its results and contrasts are exploratory. No predictions were replaced.','D, E and P denote direct, episode and same-paper recovery. Alternative scaffold Hit uses 205 eligible queries.','Rates are proportions. Means are query-weighted. Sums of binary outcomes are numerators. Missing values are unavailable.','Paired estimates use shared queries with defined values on both sides, 10,000 publication-cluster bootstrap draws and nominal 95% intervals.','Positive and negative count signed differences, not necessarily improvements. No multiplicity adjustment. Reasoning checks are proxies.']
    with pd.ExcelWriter(w/'Comparison.tmp.xlsx',engine='xlsxwriter',engine_kwargs={'options':{'strings_to_urls':False}}) as book:
        hd=book.book.add_format({'bold':True,'bg_color':'#203B54','font_color':'white','valign':'vcenter'})
        fmt=book.book.add_format({'num_format':'0.0000'})
        warn=book.book.add_format({'bg_color':'#FFE7CA'})
        for name,t in sheets.items():
            t.to_excel(book,sheet_name=name,index=False,startrow=1)
            ws=book.sheets[name];ws.freeze_panes(2,3);ws.autofilter(1,0,len(t)+1,len(t.columns)-1)
            ws.merge_range(0,0,0,len(t.columns)-1,'SARsmith   /   Validation    •    '+name+'    |    Failed gates are exploratory only',hd)
            ws.set_row(0,26)
            for j,c in enumerate(t):
                ws.write(1,j,c,hd)
                ws.set_column(j,j,max(14,len(c)+3,26 if c in ['gate','metric','comparison','query'] else 0),fmt if t[c].dtype.kind=='f' and name not in ('Denominators',) else None)
            if 'gate' in t:ws.conditional_format(2,0,len(t)+1,len(t.columns)-1,{'type':'formula','criteria':'=$B3<>"Qualified"','format':warn})
        pd.DataFrame({'Reading guide':notes}).to_excel(book,sheet_name='Guide',index=False)
        book.sheets['Guide'].set_column(0,0,175)
    os.replace(w/'Comparison.tmp.xlsx',w/'Comparison.xlsx')
    paired.to_csv(w/'Comparison.csv',index=False)
    print(time.ctime(),labels,flush=True)
if __name__=='__main__':
    last=None
    while True:
        try:
            reg=pd.read_excel(BASE/'Validation.xlsx',sheet_name='Registry')
            sig=str(reg[reg.queries==308].to_dict('records'))
            if sig!=last:refresh();last=sig
        except Exception:traceback.print_exc()
        time.sleep(180)
