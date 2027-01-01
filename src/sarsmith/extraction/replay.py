"""No live readers. Only archived material in a fresh, isolated temporary directory."""
import tempfile,shutil,json,zipfile
from .config import Path,read,verify,sha,require,write
from .preparation import prepare
from .readers import validate,check
from .ingestion import merge

def portable(t):
    for d in t['page_evidence']['render_directives']:
        r=d['render']
        r['path']='/'.join(r['path'].split('/')[-2:])
        r.pop('cached',None)
    return t

def replay(a):
    import pandas as pd
    g=a.gpt_archive.resolve()
    h=a.historical_tables.resolve()
    with tempfile.TemporaryDirectory(prefix='sar93-replay-') as tmp:
        b=Path(tmp).resolve()
        z=zipfile.ZipFile(g/'dist/extractor_000.zip')
        papers={}
        for doc in ['doc_13401','doc_47123']:
            t=json.loads(z.read('tasks/'+doc+'.json'))
            require(Path(t['source_pdf']).name==t['source_pdf'],'unsafe filename')
            pdf=b/t['source_pdf']
            pdf.write_bytes(z.read('pdfs/'+pdf.name))
            papers[doc]=dict(doi=t['doi'],pdf=str(pdf),sha256=sha(pdf))
        m=dict(batch='batch_4',reader='gpt',model='archived',papers=papers,protocol=verify(),
               sessions={'extractor_000':list(papers)})
        write(b/'manifest.json',m)
        prepare(b,m)
        prepare(b,m)
        ws=b/'readers/extractor_000'
        pages=0
        for f in (ws/'tasks').glob('*.json'):
            old=json.loads(z.read('tasks/'+f.name))
            require(portable(read(f))==portable(old),'packet mismatch '+f.name)
            shutil.copy(g/'work/results/extractor_000/answers'/f.name,ws/'answers'/f.name)
        for png in (ws/'pages').rglob('*.png'):
            require(png.read_bytes()==z.read(str(png.relative_to(ws))),'page mismatch')
            pages+=1
        require(pages==5,'missing rendered image')
        checks=validate(b,m,a)
        counts=merge(b,m,checks)
        require(merge(b,m,checks)==counts,'merge changed')
        for n,k in [('papers','paper_id'),('readings','reading_uid'),('episodes','episode_uid'),
                    ('pairs','pair_uid'),('outcomes','outcome_uid'),('hypotheses','hypothesis_uid'),
                    ('pair_hypotheses','association_uid')]:
            hist=pd.read_parquet(h/(n+'.parquet'))
            current=pd.read_csv(b/'release/tables'/(n+'.csv'),dtype=str,keep_default_na=False)
            if 'paper_id' in hist: hist=hist[hist.paper_id.isin(papers)]
            else:hist=hist[hist.pair_uid.isin(pair_ids)]
            require(sorted(hist[k])==sorted(current[k]),n+' identifiers changed')
            if n=='pairs':
                pair_ids=set(current.pair_uid)
                for key in ('parent_smiles','product_smiles'):
                    require(hist.set_index(k)[key].fillna('').sort_index().tolist()==current.set_index(k)[key].sort_index().tolist(),key+' mismatch')
        task=b/'doc_11915.json'
        task.write_bytes(zipfile.ZipFile(g/'dist/extractor_005.zip').read('tasks/'+task.name))
        bad=g/'work/results/extractor_005/answers'/task.name
        require(check(bad,task)['status']=='invalid','historical rejection not reproduced')
        print(json.dumps(dict(pages=pages,portable_packets=2,matched_ids=counts,rejected=1)))
