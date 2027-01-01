"""Validation-only post hoc upper bounds. Do not use reference losses as a selector."""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from wave_watch import BASE
from paper_clustered_uncertainty import clustered_ci_columns

X=BASE/'expansion17'
ROOT=X/'oracle19'
def load(p):
    return json.loads(p.read_bytes())

def key(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]

def read_arm(arm,supplement):
    root=ROOT/'extra' if supplement else X
    src=root/'other19.json'
    rows=load(src)
    dfile=root/'donor19.json'
    donors=load(dfile)
    assert len(rows)==len(donors)==(189 if supplement else 935)
    index={r['query']:r for r in rows}
    perm={r['query']:r['donor_query'] for r in donors}
    assert sorted(perm.values())==sorted(index)
    scores=ROOT/'extra' if supplement else ROOT
    def result(pin,r):
        file=scores/(arm+'-'+pin)/(r['pair_uid']+'.json')
        if not file.is_file():return None
        d=load(file)
        assert (d['query'],d['paper'],d['checkpoint'])==(r['query'],r['paper_id'],r['plans'][arm]['pin'])
        return d
    s,h,c=key(src),key(root/'intervene19.json'),key(dfile)
    for r,t in zip(rows,donors):
        orig=r['plans'][arm]
        z=index[t['donor_query']]
        assert t['pair_uid']==r['pair_uid'] and perm[r['query']]==z['query']
        assert z['X']!=r['X'] and z['paper_id']!=r['paper_id']
        donor=z['plans'][arm]
        assert t['plans'][arm]['other']==[[donor['H'],donor['S'],donor['ok']]]+donor['other']
        if supplement:
            a=result(s,r)
            if not a:continue
            auto=[a['autonomous']]+[a['p'+str(i)] for i in range(1,10)]
            shuffled=[a['s'+str(i)] for i in range(10)]
        else:
            a,b,ctrl=[result(k,r) for k in (h,s,c)]
            assert a and b and a['tokens']==b['tokens']
            auto=[a['autonomous']]+[b['plan'+str(i)] for i in range(1,10)]
            shuffled=[np.nan]*10
            if ctrl:
                assert ctrl['tokens']==a['tokens']
                shuffled=[ctrl['plan'+str(i)] for i in range(10)]
        row=dict(model=arm,uid=r['pair_uid'],query=r['query'],paper=r['paper_id'],donor=z['query'],checkpoint=a['checkpoint'],tokens=a['tokens'],reference=a['reference'],empty=a['empty'],shuffled_reference=a['shuffled'])
        for k,values,plan in [('generated',auto,orig),('shuffled',shuffled,donor)]:
            for i,(v,ok) in enumerate(zip(values,[plan['ok']]+[x[2] for x in plan['other']])):
                row[k+str(i)]=v
                row[k+'ok'+str(i)]=int(ok)
                if not ok and np.isfinite(v):
                    assert i and plan['other'][i-1][:2]==['','']
                    row[k+str(i)]=a['empty']
        yield row

def summarize(df):
    rows=[];intervals=[];counts=[]
    for arm,t in df.groupby('model'):
        assert t.uid.is_unique and t.checkpoint.nunique()==1
        assert t.groupby('query').paper.nunique().max()==1
        counts.append((arm,len(t),t.shuffled0.count()))
        if 935 < len(t) < 1124:t=t.iloc[:935]
        assert len(t) in (935,1124)
        for unit,x in [('records',t.copy()),('queries',t.groupby(['paper','query'],as_index=False).mean(numeric_only=True))]:
            paired=[]
            for source in ['generated','shuffled']:
                m=x[[source+str(i) for i in range(10)]].to_numpy()
                ok=x[[source+'ok'+str(i) for i in range(10)]].to_numpy()
                if not np.isfinite(m).all():continue
                best=m.min(axis=1)
                for ref in ['empty','reference']:
                    assert np.isfinite(x[ref]).all()
                rows.append(dict(arm=arm,unit=unit,source=source,n=len(x),papers=x.paper.nunique(),published=x.reference.mean(),empty=x['empty'].mean(),mean10=m.mean(),oracle=best.mean(),valid_only_oracle=np.where(ok==1,m,np.inf).min(axis=1).mean(),better_than_empty=int((best<x['empty']).sum()),better_than_published=int((best<x.reference).sum()),beats_empty_by_005=int((best<x['empty']-.005).sum()),beats_ref_by_005=int((best<x.reference-.005).sum()),fraction_empty=(best<x['empty']).mean(),fraction_published=(best<x.reference).mean()))
                paired.append(best)
            if len(paired)==2:
                d=paired[0]-paired[1]
                vals=np.column_stack([d,(paired[0]<x['empty']).astype(float)-(paired[1]<x['empty']).astype(float),(paired[0]<x.reference).astype(float)-(paired[1]<x.reference).astype(float)])
                for metric,(v,lo,hi) in zip(['minimum loss','beats empty','beats published'],clustered_ci_columns(x.paper.tolist(),vals,n_boot=10000)):
                    intervals.append(dict(arm=arm,unit=unit,metric=metric,generated_minus_shuffled=v,low=lo,high=hi))
    print(counts,flush=True)
    return pd.DataFrame(rows),pd.DataFrame(intervals)

if __name__=='__main__':
    df=pd.DataFrame([r for a in ('A5','A6') for j in (False,True) for r in read_arm(a,j)])
    df.to_csv(X/'plan_scores.csv',index=False)
    s,ci=summarize(df)
    print(s.to_string(index=False));print(ci.to_string(index=False))
    info=['Teacher-forced product-token NLL. Lower is better. Validation only.',
          'Each query uses its own ten plans, or the same ten intact plans from another query in the same model.',
          'One-to-one random permutation, distinct publications and parents, separately within original and late cohorts.',
          'Records choose the minimum per reference. Queries average records for each plan, then select one plan per query.',
          'Strict comparisons. Failed plans retain their empty conditioning. Valid-only excludes those positions.',
          'The oracle sees the target. This is an upper bound and cannot be used for autonomous selection.',
          'Confidence intervals use 10,000 publication-clustered bootstrap draws. One fixed random permutation.',
          'Report shuffled comparisons only for complete matched cohorts. Record weights are uniform within query.']
    with pd.ExcelWriter(X/'PlanSelection.tmp.xlsx',engine='xlsxwriter') as w:
        for k,v in [('Summary',s),('Paired',ci),('Protocol',pd.DataFrame({'Definitions':info})),('Per record',df)]:
            v.to_excel(w,sheet_name=k,index=False,freeze_panes=(1,1))
            sh=w.sheets[k];sh.set_column(0,len(v.columns),128 if k=='Protocol' else 24)
            sh.autofilter(0,0,len(v),max(0,len(v.columns)-1))
    (X/'PlanSelection.tmp.xlsx').replace(X/'PlanSelection.xlsx')
