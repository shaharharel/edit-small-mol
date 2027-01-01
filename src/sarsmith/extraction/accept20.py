"""Native Codex reproducibility panel. Four independent contexts, five turns each."""
from .config import *
from .readers import check
from .cli import lock
import concurrent.futures,zipfile,time,re,shutil,uuid
MODEL='gpt-6.1-terra'

from .briefs import gpt as prompt

def duplicate_panel(csv_path, table):
    import csv, pandas as pd
    with csv_path.open(encoding="utf-8-sig") as stream:
        ids=[r["paper_id"] for r in csv.DictReader(stream)]
    require(len(ids)==len(set(ids))==20 and all(re.fullmatch(r"doc_[0-9]+",d) for d in ids),"require 20 distinct paper IDs")
    df=pd.read_parquet(table).set_index("paper_id",verify_integrity=True)
    result={}
    for d in ids:
        require(d in df.index,"not in duplicate inventory: "+d)
        row=df.loc[d]
        require(row.primary_status==row.duplicate_status=="passed","incomplete readings: "+d)
        pair=[row.primary_session,row.duplicate_session]
        require(len(set(pair))==2 and all(re.fullmatch(r"s[0-9]+",x) for x in pair) and row.primary_reading!=row.duplicate_reading,"invalid sessions")
        result[d]=pair
    return result

def blinded_group(g,group):
    import io
    files={}
    for d,pair in group:
        first=None
        for session in pair:
            with zipfile.ZipFile(g/'dist'/f'extractor_{int(session[1:]):03}.zip') as archive:
                t='tasks/'+d+'.json'
                pdf='pdfs/'+json.loads(archive.read(t))['source_pdf']
                current={k:archive.read(k) for k in archive.namelist() if not k.endswith('/') and
                         (k in (t,pdf,'START_HERE_EXTRACTOR.md') or k.startswith(('tools/','instructions/','pages/'+d+'/')))}
                require(pdf in current and (first is None or first==current),'different historical packets: '+d)
                first=current
        for k,v in first.items():
            require(files.setdefault(k,v)==v,'inconsistent shared files')
    files['ASSIGNMENT.md']=('# Your papers\n\n'+''.join('- `'+d+'`\n' for d,_ in group)).encode()
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as out:
        for k,v in sorted(files.items()):out.writestr(zipfile.ZipInfo(k),v)
    return buf

def prepare_panel(dest,g,selection):
    verify()
    require(not dest.exists(),'panel already exists')
    dest.mkdir(mode=0o700,parents=True)
    panel={}
    seen=set()
    for i in range(4):
        name=f'extractor_{i:03}'
        group=list(selection.items())[5*i:5*i+5]
        path=blinded_group(g,group)
        folder=dest/uuid.uuid4().hex
        with zipfile.ZipFile(path) as z:
            for member in z.infolist():
                p=folder/member.filename
                require(p.resolve().is_relative_to(folder) and not member.filename.startswith('/'),'unsafe member')
                if member.is_dir():continue
                require(member.filename.split('/')[0] in ('instructions','tools','pages','tasks','pdfs','ASSIGNMENT.md','START_HERE_EXTRACTOR.md'),'unexpected file')
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_bytes(z.read(member))
        for n in ['RULES.md','DISPATCH_BRIEF.md','CLARIFICATIONS.md','check_my_submission.py']:
            require(sha(folder/('tools' if n.endswith('.py') else 'instructions')/n)==sha(BUNDLE/n),'contract drift')
        require(sha(folder/'START_HERE_EXTRACTOR.md')==sha(HERE/'START_HERE_EXTRACTOR.md'),'starter drift')
        docs=[d for d,_ in group]
        require(set(docs)=={p.stem for p in (folder/'tasks').glob('*.json')},'group mismatch')
        require(len(docs)==5 and not seen.intersection(docs),'panel overlap')
        seen.update(docs)
        for n in ('answers','reports','pages'):(folder/n).mkdir(exist_ok=True)
        panel[name]=dict(workspace=folder.name,docs=docs,archive_sha256=hashlib.sha256(path.getvalue()).hexdigest())
    require(seen==set(selection),'wrong historical panel')
    write(dest/'sessions.json',selection)
    write(dest/'panel.json',panel)

def worker(dest,name,entry):
    ws=dest/entry['workspace']
    record=dest/'ledger'/name
    record.mkdir(parents=True,exist_ok=True)
    with lock(record):
        session=record/'session.json'
        for i,doc in enumerate(entry['docs'],1):
            receipt=record/(doc+'.json')
            if receipt.exists():continue
            reports=ws/'reports'/doc
            reports.mkdir(exist_ok=True)
            previous=''
            for n in (1,2,3):
                run=record/f'{doc}-{n}'
                run.mkdir(exist_ok=True)
                if not (run/'verified.json').exists():
                    require(not (run/'started.json').exists(),'inspect interrupted native turn before retry')
                    question=prompt(doc,i,n,previous)
                    cmd=['codex','exec']
                    if session.exists():cmd+=['resume']
                    cmd+=['--ignore-user-config','--skip-git-repo-check','--model',MODEL,'-c','model_reasoning_effort="high"','-c','sandbox_mode="workspace-write"','--json']
                    if session.exists():cmd.append(read(session)['thread_id'])
                    cmd.append('-')
                    env={k:v for k,v in os.environ.items() if k in ('PATH','HOME','USER','LANG','TMPDIR','SHELL','TERM')}
                    start=time.time()
                    write(run/'started.json',dict(start=start,prompt=question))
                    with (run/'events').open('w') as out,(run/'stderr').open('w') as err:
                        rc=subprocess.run(cmd,cwd=ws,env=env,text=True,input=question,stdout=out,stderr=err).returncode
                    events=[json.loads(l) for l in (run/'events').read_text().splitlines() if l.startswith('{')]
                    done=[r for r in events if r.get('type')=='turn.completed']
                    require(rc==0 and done,'native turn failed, inspect '+str(run))
                    if not session.exists():write(session,next(e for e in events if e['type']=='thread.started'))
                    answer=ws/'answers'/(doc+'.json')
                    result=check(answer,ws/'tasks'/answer.name)
                    if answer.is_file():shutil.copyfile(answer,run/'answer.json')
                    result.update(duration=time.time()-start,usage=done[-1].get('usage'),attempt=n)
                    write(run/'verified.json',result)
                result=read(run/'verified.json')
                if result['status']=='passed':break
                previous=result.get('detail','Submission missing.')
            write(receipt,result)
            print(name,doc,result['status'],flush=True)
if __name__=='__main__':
    base=Path(sys.argv[1]).resolve()
    require(not base.is_relative_to(ROOT) and 'B03' not in base.parts,'external panel only')
    require(len(sys.argv)>=5,"expected destination, GPT root, panel.csv and duplicates.parquet")
    selection=duplicate_panel(Path(sys.argv[3]),Path(sys.argv[4]))
    if not (base/'panel.json').exists():prepare_panel(base,Path(sys.argv[2]),selection)
    require(read(base/'sessions.json')==selection,"panel mismatch")
    require({d for entry in read(base/'panel.json').values() for d in entry['docs']}==set(selection),"panel drift")
    if '--run-native' in sys.argv:
        verify()
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            jobs=[pool.submit(worker,base,k,v) for k,v in read(base/'panel.json').items()]
            for job in concurrent.futures.as_completed(jobs):job.result()
