"""Offline matched comparison using the frozen builder. No extra reader calls."""
from .config import *
from .preparation import prepare
from .ingestion import merge
from .replay import portable
from .readers import validate
from types import SimpleNamespace
import shutil,zipfile,collections,time,re

def build_panel(dest,g):
    panel=read(dest/'panel.json')
    b=dest/'historical'
    papers={}
    sessions={}
    for name,slot in panel.items():
        ws=dest/slot['workspace']
        sessions[name]=slot['docs']
        for doc in slot['docs']:
            t=read(ws/'tasks'/(doc+'.json'))
            pdf=ws/'pdfs'/t['source_pdf']
            papers[doc]=dict(pdf=str(pdf),doi=t['doi'],sha256=sha(pdf))
    m=dict(batch='historical',reader='gpt',model='archived',papers=papers,sessions=sessions,protocol=NAME,pin=verify())
    if not (b/'manifest.json').exists():write(b/'manifest.json',m)
    require(read(b/'manifest.json')==m,'fixture manifest drift')
    prepare(b,m)
    png=0
    mismatches=[]
    for name,slot in panel.items():
        ws=b/'readers'/name
        zpath=g/'dist'/(name+'.zip')
        require(sha(zpath)==slot['archive_sha256'],'archive drift')
        with zipfile.ZipFile(zpath) as z:
            for doc in slot['docs']:
                f=ws/'tasks'/(doc+'.json')
                if portable(read(f))!=portable(json.loads(z.read('tasks/'+f.name))):mismatches.append(doc)
                shutil.copyfile(g/'work/results'/name/'answers'/f.name,ws/'answers'/f.name)
            pages={n for n in z.namelist() if n.endswith('.png')}
            require(pages=={str(p.relative_to(ws)) for p in (ws/'pages').rglob('*.png')},'page set drift')
            for page in pages:
                require(z.read(page)==(ws/page).read_bytes(),'page drift')
                png+=1
    require(not mismatches,'packet differences '+str(mismatches))
    counts=merge(b,m,validate(b,m,SimpleNamespace(workers=4)))
    write(dest/'equivalence.json',dict(packets=len(papers),pages=png,counts=counts))
    return m

if __name__=='__main__' and sys.argv[1]=='build':
    build_panel(Path(sys.argv[2]),Path(sys.argv[3]))

def reingest(dest,g,kind):
    """Preserve original batch namespace for identifier checks, separate result trees."""
    import pandas as pd
    panel=read(dest/'panel.json')
    result={}
    for name,slot in panel.items():
        base=dest/'historical'
        m=read(base/'manifest.json')
        status=g/'work/results'/name
        batch=read(status/'session.json')['batch']
        src=base/'readers'/name
        b=dest/kind/name
        docs=slot['docs']
        if kind=='new':
            docs=[d for d in docs if read(dest/'ledger'/name/(d+'.json'))['status']=='passed']
        if not docs:continue
        sub=dict(m,batch=batch,papers={d:m['papers'][d] for d in docs},sessions={name:docs})
        if not (b/'ready.json').exists():
            write(b/'manifest.json',sub)
            write(b/'key.json',{k:v for k,v in read(base/'key.json').items() if 'doc_'+k in docs})
            ws=b/'readers'/name
            for d in docs:
                for folder in ('answers','tasks'):
                    f=Path(folder)/(d+'.json')
                    (ws/folder).mkdir(parents=True,exist_ok=True)
                    source=src if kind=='archive' else dest/slot['workspace']
                    shutil.copyfile(source/f,ws/f)
            from .preparation import hashes
            write(b/'inputs'/(name+'.json'),hashes(ws/'tasks') and {'tasks/'+k:v for k,v in hashes(ws/'tasks').items()})
            write(b/'ready.json',dict(key=sha(b/'key.json'),manifest=sha(b/'manifest.json'),inputs=hashes(b/'inputs')))
        checks=validate(b,sub,SimpleNamespace(workers=3))
        for r in checks:
            if kind=='archive':r['attempts']=read(status/'checkpoints'/(r['paper']+'.json'))['attempts']
            else:r['attempts']=read(dest/'ledger'/name/(r['paper']+'.json'))['attempt']
        merge(b,sub,checks)
        for f in (b/'release/tables').glob('*.csv'):
            result.setdefault(f.stem,[]).append(pd.read_csv(f,dtype=str,keep_default_na=False))
    return {k:pd.concat(v,ignore_index=True) for k,v in result.items()}

def confirm(dest,g,h):
    import pandas as pd
    tables=reingest(dest,g,'archive')
    result={}
    for n,k in [('readings','reading_uid'),('episodes','episode_uid'),('pairs','pair_uid'),('outcomes','outcome_uid'),('hypotheses','hypothesis_uid'),('pair_hypotheses','association_uid')]:
        t=tables[n].set_index(k)
        hist=pd.read_parquet(h/(n+'.parquet')).set_index(k)
        missing=t.index.difference(hist.index)
        require(not len(missing) and t.index.is_unique,'unmatched identifiers '+n+str(len(missing)))
        common=hist.loc[t.index]
        result[n]=dict(matched_ids=len(t))
        for col in ('parent_smiles','product_smiles','before_label','after_label','observed_direction','hypothesis_text','strategy','objective','pair_evidence','change_quote'):
            if col in t and col in common:
                result[n][col]=int((t[col]==common[col].fillna('').astype(str)).sum())
    write(dest/'archive_reproduction.json',result)

if __name__=='__main__' and sys.argv[1]=='confirm':confirm(*map(Path,sys.argv[2:]))

def compare(dest,g):
    import pandas as pd
    from datetime import datetime
    rows=[]
    times=[]
    for name,entry in read(dest/'panel.json').items():
        log=dest/'ledger'/name
        original=g/'work/results'/name
        for pos,d in enumerate(entry['docs'],1):
            base=read(original/'checkpoints'/(d+'.json'))
            result=read(log/(d+'.json'))
            trials=[read(log/f'{d}-{i}'/'verified.json') for i in range(1,result['attempt']+1)]
            start=read(log/f'{d}-1/started.json')['start']
            times.extend([start,read(log/f"{d}-{result['attempt']}/started.json")['start']+trials[-1]['duration']])
            elapsed=sum((datetime.fromisoformat(t['end'])-datetime.fromisoformat(t['start'])).total_seconds() for t in base['turns'])
            a=(original/'logs'/base['turns'][-1]['log'])
            if not a.exists():a=original/'logs'/(base['turns'][-1]['log']+'.log')
            count=re.findall(r'tokens used\s+([0-9,]+)',a.read_text(errors='replace'))
            usage=trials[-1]['usage']
            rows.append(dict(session=name,doc=d,old_pass=base['passed'],new_pass=result['status']=='passed',
                old_attempts=base['attempts'],new_attempts=len(trials),old_seconds=elapsed,new_seconds=sum(t['duration'] for t in trials),
                old_final_banner=int(count[-1].replace(',','')) if count else None,
                new_cumulative_uncached_plus_output=usage['input_tokens']-usage['cached_input_tokens']+usage['output_tokens'],
                warnings=result.get('warnings'),error=result.get('detail','')[:200] if result['status']!='passed' else ''))
    raw=pd.DataFrame(rows)
    passed=set(raw[raw.new_pass & raw.old_pass].doc)
    arch=reingest(dest,g,'archive')
    new=reingest(dest,g,'new')
    def profile(t):
        p=t['pairs']
        p=p[p.paper_id.isin(passed)]
        e=t['episodes']
        e=e[e.paper_id.isin(passed)]
        o=t['outcomes']
        o=o[o.paper_id.isin(passed)].merge(p[['pair_uid','before_label','after_label']],on='pair_uid',validate='many_to_one')
        return e,p,o
    x,y=map(profile,[arch,new])
    summary=[]
    for label,a,b in zip(('episodes','pairs','outcomes'),x,y):
        summary.append([label,len(a),len(b),None,None])
    def compare_set(label,frames,keys):
        sets=[]
        for df in frames:
            data=df[keys].apply(lambda col:col.str.strip())
            sets.append(set(data[(data!='').all(axis=1)].itertuples(index=False,name=None)))
        a,b=sets
        summary.append([label,len(a),len(b),len(a&b),len(a|b)])
        return a,b
    keys=['paper_id','before_label','after_label']
    a,b=compare_set('Directed label pairs',[x[1],y[1]],keys)
    compare_set('Resolved molecular pairs',[x[1],y[1]],['paper_id','parent_smiles','product_smiles'])
    compare_set('Product labels',[x[1],y[1]],['paper_id','after_label'])
    common=keys+['endpoint','units','value_before','value_after']
    compare_set('Exact endpoint and values',[x[2],y[2]],common)
    for field in ['observed_direction','desired_direction','objective_met']:
        maps=[]
        for df in (x[2],y[2]):
            vals=df.groupby(common)[field].agg(set)
            maps.append({k:next(iter(v)) for k,v in vals.items() if len(v)==1 and '' not in v and all(k[:4])})
        f,h=maps
        ids=f.keys()&h.keys()
        summary.append([field,len(f),len(h),sum(f[k]==h[k] for k in ids),len(ids)])
    for field in ['objective','hypothesis_text','strategy']:
        summary.append([field+' populated',sum(x[0][field]!=''),sum(y[0][field]!=''),None,None])
    for idx,r in raw.iterrows():
        if not r.new_pass:continue
        for label,s in [('old',a),('new',b),('shared',a&b)]:
            raw.loc[idx,label+'_pairs']=sum(k[0]==r.doc for k in s)
    summary=pd.DataFrame(summary,columns=['metric','historical','new','shared_or_agree','union_or_matched'])
    summary.to_csv(dest/'consistency.csv',index=False)
    raw.to_csv(dest/'papers.csv',index=False)
    cost=raw[['old_attempts','new_attempts','old_seconds','new_seconds']].sum().to_dict()
    cost.update(wall_seconds=max(times)-min(times),papers=len(raw),accepted=len(passed))
    write(dest/'overhead.json',cost)
    with pd.ExcelWriter(dest/'Native20.xlsx',engine='xlsxwriter') as writer:
        for sheet,df in [('Matched accepted papers',summary),('All readings',raw),('Cost',pd.DataFrame([cost])),
              ('Archived replay',pd.DataFrame(read(dest/'archive_reproduction.json')).T.reset_index()),
              ('Definitions',pd.DataFrame({'Interpretation':[
                 'All readings includes unsuccessful attempts. Scientific comparisons restrict to papers accepted in both arms.',
                 'Counts use distinct within-paper directed pairs. Overlap is reproducibility, not correctness.',
                 'Molecular pairs use exact resolved SMILES. Endpoint matching requires identical labels, units, names and raw values.',
                 'Direction and verdict agreement excludes ambiguous or missing labels. Denominator is shared unambiguous measurements.',
                 'Times sum active native turns including corrections. Wall time includes concurrency. Token counters are cumulative within sessions.',
                 'Pass means deterministic checker pass only. No external scientific judge was used.']}))]:
            df.to_excel(writer,index=False,sheet_name=sheet)
            ws=writer.sheets[sheet]
            ws.freeze_panes(1,1)
            ws.autofilter(0,0,len(df),len(df.columns)-1)
            for j,c in enumerate(df):
                ws.set_column(j,j,125 if sheet=='Definitions' else min(51,max(13,len(c)+3,df[c].astype(str).str.len().max()+2)))
    print(cost)
if __name__=='__main__' and sys.argv[1]=='compare':compare(*map(Path,sys.argv[2:]))
