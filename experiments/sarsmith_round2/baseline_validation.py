"""Score validation-only CPU methods with the existing release scorer."""
from validation_score import references
from official import score,unpack,met
from wave_watch import BASE
import json,sys,pandas as pd,numpy as np,hashlib
from paper_clustered_uncertainty import clustered_ci_columns
root=BASE/'baselines-validation'

def run(method):
    assert method in ('random','frequent','Mol2Mol')
    refs=references()
    panel=set(refs)
    assert len(panel)==308
    if method=='Mol2Mol':
        mask=root/'validation_clean_ids.txt'
        assert hashlib.sha256(mask.read_bytes()).hexdigest()==json.loads((root/'exposure_totals.json').read_text())['mask_sha256']
        panel=set(mask.read_text().splitlines())
        assert panel<=refs.keys()
    data=[]
    for q in sorted(panel):
        path=root/method/(q+'.json')
        doc=json.loads(path.read_bytes())
        assert doc['input']['query_id']==q
        smiles=unpack(method,q,doc)
        rows=list(score(method,q,doc,refs[q]))
        assert [r['K'] for r in rows]==[1,2,5,10,20]
        for r in rows:
            k=r['K']
            for flag in ('retain','change'):
                hits=[s['hit'] for s in r['direct_strata'] if s['scaffold']==flag]
                r[flag+'_hit']=int(any(hits)) if hits else None
                r[flag+'_recall']=np.mean(hits) if hits else None
            r.update(connected_fraction=sum(met.accept_generated(y).ok for y in smiles[:k])/k,
                     checkpoint=doc['checkpoint'],prediction_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        data.extend(rows)
    df=pd.DataFrame(data)
    df.to_json(root/(method+'.jsonl'),orient='records',lines=True)
    df.groupby('K').mean(numeric_only=True).to_csv(root/(method+'.csv'))
    print(method,len(panel),df.groupby('K').hit_D.sum(),flush=True)
    compare(method,df,panel,refs)

def compare(method,df,panel,refs):
    inv=pd.read_csv(BASE/'validation20v2/predictions.csv')
    stats=[]
    for arm,group in inv[inv['query'].isin(panel)].groupby('arm'):
        if len(group)!=len(panel):continue
        x=pd.DataFrame([row for path in group.score for row in json.load(open(path))])
        for col in ['hit_D','hit_E','hit_P','novel_scaffold','alternative_scaffold_recall','change_hit','change_recall','recall_D','recall_E','recall_P','parent','scaffold_diversity','valid','yield_nonparent','diversity']:
            a,b=[v.pivot(index='query',columns='K',values=col).astype(float) for v in (x,df)]
            assert a.index.equals(b.index)
            for mask in {tuple((a[k].notna() & b[k].notna())) for k in a.columns}:
                ks=[k for k in a.columns if tuple(a[k].notna() & b[k].notna())==mask]
                if not any(mask):continue
                aa,bb=a.loc[list(mask),ks],b.loc[list(mask),ks]
                papers=[refs[q].paper_id for q in aa.index]
                for k,(delta,low,high) in zip(aa.columns,clustered_ci_columns(papers,(aa-bb).values,n_boot=10000)):
                    stats.append(dict(first=arm,second=method,K=k,metric=col,n=len(aa),papers=len(set(papers)),left=aa[k].mean(),right=bb[k].mean(),delta=delta,low=low,high=high))
    pd.DataFrame(stats).to_csv(root/(method+'-paired.csv'),index=False)
if __name__=='__main__':run(sys.argv[1])
