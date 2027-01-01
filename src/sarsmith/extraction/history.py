"""Read-only historical evidence import. Run separately from new-batch preparation."""
import csv, gzip, hashlib, io, json, sqlite3, zipfile
from collections import Counter
from pathlib import Path
import pandas as pd

def sha(b):
    return hashlib.sha256(b).hexdigest()

def audit(repo, gpt, recovery, dataset, db, output):
    b=repo/'data/sarsmith_expansion/B03'
    bundle=repo/'experiments/covalentformer/v9_3_final'
    selected=json.loads((b/'SELECTED_MANIFEST.json').read_bytes())
    plan=json.loads((b/'ASSIGNMENT_MANIFEST.json').read_bytes())
    assert plan['meta']==selected['papers']
    ids={k:'doc_'+v['chembl_doc_id'] for k,v in plan['meta'].items()}
    sql=sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)
    assert len(set(ids.values()))==len(ids)==3000
    for doi,p in ids.items():
        doc=int(p[4:])
        assert sql.execute('select lower(doi) from docs where doc_id=?',(doc,)).fetchone()==(doi,)
        assert sql.execute('select count(distinct compound_key) from compound_records where doc_id=?',(doc,)).fetchone()[0]==int(plan['meta'][doi]['n_compounds'])
    assigned=Counter(p for s in plan['sessions'] for p in s['papers'])
    assert assigned==Counter(ids.keys())+Counter(selected['duplicate_readings'])
    assert all(len(s['papers'])==len(set(s['papers'])) for s in plan['sessions'])
    exclude={r['normalized_doi']:r for r in csv.DictReader((b/'EXCLUDED_DOIS.csv').open())}
    assert not set(ids)&set(exclude)
    a=zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(recovery).read('archives/CovalentFormer_D5K_review_v1.zip')))
    ca=json.loads(a.read('reconciliation/ASSIGNMENT_CLAUDE.json'))
    assert hashlib.md5((bundle/'check_my_submission.py').read_bytes()).hexdigest().encode() in a.read('scripts/checker_sweep_claude.py')
    records={}
    def add(batch,session,pid,doi,**meta):
        doi=doi.lower().strip()
        entry=records.setdefault(pid,dict(doi=doi,readings=[]))
        assert entry['doi']==doi
        entry['readings'].append(dict(batch=batch,session=session,**meta))
    checks=Counter()
    files=json.loads((gpt/'FROZEN_MANIFEST.json').read_bytes())['files']
    for name,info in sorted(files.items()):
        if not name.endswith(".zip"):continue
        raw=(gpt/'dist'/name).read_bytes()
        assert sha(raw)==info['sha256']
        z=zipfile.ZipFile(io.BytesIO(raw))
        for f in bundle.iterdir():
            if f.is_file() and f.suffix in ('.md','.py'):
                member=('tools/' if f.suffix=='.py' else 'instructions/')+f.name
                checks[f.name]+=z.read(member)==f.read_bytes()
        for item in z.namelist():
            if item.startswith('tasks/') and item.endswith('.json'):
                t=json.loads(z.read(item))
                add('B01',name[:-4],t['task_id'],t['doi'],packet=sha(z.read(item)),pdf=sha(z.read('pdfs/'+t['source_pdf'])))
    print('bundle',checks,flush=True)
    assert len(checks)==4 and set(checks.values())=={630}
    for s in ca['sessions']:
        for pid in s['papers']:
            add('B02',s['session'],pid,ca['meta'][pid]['doi'],cohort=ca['meta'][pid]['cohort'])
    shared={k for k,v in records.items() if len({r['batch'] for r in v['readings']})>1}
    print('historic',len(records),'shared',len(shared),'overlap',len(set(records)&set(ids.values())),flush=True)
    assert len(shared)==300 and not set(records)&set(ids.values())
    assert not set(ids)&{v['doi'] for v in records.values()}
    for pid in shared:records[pid]['shared300']=True
    for batch,source in [('B01',(gpt/'work/timing_and_status.csv').open()),('B02',io.StringIO(a.read('reconciliation/timing_and_status.csv').decode()))]:
        counts=Counter()
        for row in csv.DictReader(source):
            r,=[r for r in records[row['paper']]['readings'] if r['session']==row['archive']]
            r.update({k:row[k] for k in ['passed','attempts','model','effort','excluded','errors']})
            if batch=='B02':
                r['reported_model']=r.pop('model')
                r['evidence']='hardcoded checker sweep; actual reader unknown'
            else:r['evidence']='coordinator timing record'
            counts[(row['model'],row['passed'],row['excluded'])]+=1
        print(batch,counts)
    for s in plan['sessions']:
        for doi in s['papers']:add('B03',s['session_id'],ids[doi],doi,status='assigned')
    for batch,d in [('B01',pd.read_parquet(repo/'data/v93_production_reference/tables/papers.parquet')),('B02',pd.read_csv(repo/'data/v93_claude2k_ingest/reference/papers.csv'))]:
        for r in d.itertuples():
            records[r.paper_id].setdefault('paper_tables',[]).append(batch)
    for split in ('train','validation','test'):
        d=pd.read_parquet(dataset/(split+'.parquet'),columns=['paper_id','doi','core','eligible','query','partition'])
        assert set(d.partition)=={split}
        print(split,len(d),d.eligible.sum(),d.core.sum(),d[d.core].paper_id.nunique(),d[d.core]['query'].nunique())
        for pid,group in d.groupby('paper_id'):
            assert pid not in ids.values() and not set(group.doi.str.lower())&set(ids)
            v=records[pid]
            assert 'partition' not in v
            v.update(partition=split,core_rows=int(group.core.sum()),extended_eligible=int(group.eligible.sum()))
    out=dict(publications=records,exclude=exclude,sources={f.name:sha(f.read_bytes()) for f in [b/'ASSIGNMENT_MANIFEST.json',b/'SELECTED_MANIFEST.json',b/'EXCLUDED_DOIS.csv',dataset/'SHA256SUMS',gpt/'FROZEN_MANIFEST.json',recovery]})
    output.write_bytes(gzip.compress(json.dumps(out,sort_keys=True,separators=(',',':')).encode(),mtime=0))
