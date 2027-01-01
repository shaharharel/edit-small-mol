import argparse,fcntl,json,re,contextlib,os
from collections import Counter
from .config import HERE,Path,ROOT,NAME,verify,sha,require,write,read
from .registry import select
from .preparation import prepare,verify_files
from .readers import validate
from .ingestion import merge

def parse(argv):
    p=argparse.ArgumentParser(description=NAME)
    p.add_argument('action',choices='doctor replay claim collect complete heartbeat launch turn all prepare run resume validate merge report status release'.split())
    p.add_argument('--batch')
    p.add_argument('--gpt-archive',type=Path,default=Path.home()/'Downloads/covalentformer_labelling_task/v93_prod3000')
    p.add_argument('--historical-tables',type=Path,default=ROOT/'data/v93_production_reference/tables')
    p.add_argument('--root',type=Path,default=Path.home()/'Documents/SARsmith/extraction')
    src=p.add_mutually_exclusive_group()
    src.add_argument('--papers',type=Path)
    src.add_argument('--sample',type=int)
    p.add_argument('--pdf-root',type=Path,default=Path.home()/'Documents/github/paper_extract')
    p.add_argument('--exclude-existing',action='store_true',help='always enforced')
    p.add_argument('--reader','--backend',choices=['claude','gpt'])
    p.add_argument('--native',action='store_true',default=True)
    p.add_argument('--lease-seconds',type=int,default=3600)
    p.add_argument('--assignment',dest='token')
    p.add_argument('--position',type=int,default=1)
    p.add_argument('--attempt',type=int,default=1)
    for opt in ('owner','token','worker','observed-model','evidence'):
        p.add_argument('--'+opt)
    p.add_argument('--model')
    p.add_argument('--seed',type=int,default=20270101)
    p.add_argument('--duplicate-rate',type=float,default=.05)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--accepted-only',action='store_true')
    p.add_argument('--execute-readers',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--attempts',type=int,default=3)
    p.add_argument('--timeout',type=int,default=1800)
    p.add_argument('--include',nargs='*',default=[])
    a=p.parse_args(argv)
    if a.execute_readers:require(a.action=='run' and a.reader=='gpt','only explicit native GPT dispatch supported')
    require(a.action!='all','use prepare then launch or run')
    if a.action=='complete':a.action='collect'
    a.requested_backend=a.reader
    a.reader=a.reader or 'claude'
    a.model=a.model or {'claude':'claude-opus-5','gpt':'gpt-6.1-terra'}[a.reader]
    require(0<=a.duplicate_rate<=1 and min(a.workers,a.timeout,a.attempts,a.lease_seconds)>0,'invalid settings')
    a.root=a.root.expanduser().resolve()
    require(not a.root.is_relative_to(ROOT) and 'sarsmith_expansion' not in a.root.parts,'use external registry')
    if a.action in ('doctor','replay'):return a
    require(a.batch,'--batch required')
    for name in [a.batch,*a.include]:
        require(re.fullmatch('B[0-9]{2,}',name) and name==f'B{int(name[1:]):02}' and int(name[1:])>=4,'reserved or unsafe batch')
        require(not (a.root/name).is_symlink(),'symlink batch')
    return a

@contextlib.contextmanager
def lock(path):
    fd=os.open(path,os.O_RDONLY)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX)
        yield
    finally:os.close(fd)

def safe(b):
    for path in b.rglob('*'):
        require(not path.is_symlink() and (path.is_dir() or path.stat().st_nlink==1),'linked artifact: '+str(path))

def report(b,m):
    results=[read(p) for p in (b/'checks').glob('*/*.json')]
    n=sum(map(len,m['sessions'].values()))
    ledger=read(b/'native.json') if (b/'native.json').exists() else {}
    return dict(native_active=sum(v[-1]['state']=='assigned' for v in ledger.values()),batch=m['batch'],protocol=NAME,papers=len(m['papers']),sessions=len(m['sessions']),
                readings=n,duplicates=len(m['duplicates']),unchecked=n-len(results),
                status=dict(Counter(r['status'] for r in results)),ready=(b/'ready.json').exists(),
                released=(b/'release/receipt.json').exists())

def release(a,b):
    ids=set()
    members={}
    for name in sorted(set([a.batch,*a.include])):
        base=a.root/name
        safe(base)
        p=base/'release/receipt.json'
        receipt=read(p)
        verify_files(p.parent,receipt['files'])
        m=read(base/'manifest.json')
        require(sha(base/'manifest.json')==read(base/'ready.json')['manifest'],'manifest changed')
        require(not ids.intersection(m['papers']),'overlap between releases')
        ids.update(m['papers'])
        members[name]=dict(receipt=sha(p),manifest=sha(base/'manifest.json'),counts=receipt['counts'])
    out=b/'releases'/('-'.join(members)+'.json')
    doc=dict(papers=len(ids),members=members)
    if out.exists():require(read(out)==doc,'immutable release mismatch')
    else:write(out,doc)
    return doc

def main(argv=None):
    a=parse(argv)
    if a.action=='replay':
        from .replay import replay
        return replay(a)
    if a.action=='doctor':
        from .doctor import doctor
        result=doctor(a)
        print(json.dumps(result,indent=2))
        if not result['ok']:raise SystemExit(2)
        return
    b=a.root/a.batch
    pin=verify()
    path=b/'manifest.json'
    if a.action in ('prepare','all') and not path.exists():
        if not a.dry_run:a.root.mkdir(parents=True,exist_ok=True)
        with lock(a.root) if a.root.exists() else contextlib.nullcontext():
            require(not b.exists(),'unregistered batch directory')
            m=dict(select(a),execution='gpt3k' if a.reader=='gpt' else 'claude-native',operations=sha(HERE/'operations.json'),native=True,workers=a.workers,attempts=a.attempts,lease_seconds=a.lease_seconds,batch=a.batch,protocol=NAME,pin=pin)
            if not a.dry_run:write(path,m)
    else:
        m=read(path)
        require(not a.requested_backend or m['reader']==a.reader,'backend differs from frozen assignment')
        require(m['batch']==a.batch and m['pin']==pin,'batch or protocol mismatch')
        if a.action=='prepare':require(a.sample is None and a.papers is None,'assignments frozen; rerun prepare without source')
    if a.dry_run or a.action=='status':
        summary=report(b,read(path) if path.exists() else m)
        progress=b/'gpt3k/work/progress.json'
        if progress.exists():summary['historical']=read(progress)
        print(json.dumps(summary))
        return
    if a.action=='run' and a.execute_readers:
        from .historical import run
        run(b,m)
        print(json.dumps(report(b,read(path) if path.exists() else m)))
        return
    if m.get('execution')=='gpt3k' and a.action in ('launch','run','claim','resume','turn'):
        raise ValueError('Start or resume with run --backend gpt --execute-readers')
    with lock(b):
        from .native import handoff,launch
        require(m.get('native'),'archived batches are read-only')
        require(not a.observed_model or a.evidence,'runtime model requires evidence')
        if a.action in ('claim','heartbeat','collect','turn','resume') or (a.action=='validate' and a.token):
            if a.action not in ('claim','resume'):require(a.token and a.owner,'owner and assignment required')
            print(json.dumps(handoff(b,m,a)))
            return
        if a.action in ('launch','run'):
            print(json.dumps(launch(b,m)))
            return
        safe(b)
        if a.action in ('merge','validate','release'):
            if m['reader']=='gpt' and (b/'gpt3k').exists():
                from .historical import reconcile
                failures=reconcile(b,m)
                require(not failures or a.accepted_only,'review failed historical readings')
            else:failures=handoff(b,m,a)
            if failures:
                require(a.action in ('merge','validate','release'),'invalid failed subset')
                denied={(r['archive'],r['paper']) for r in failures}
                require(all(r.get('status')!='passed' and not r.get('passed') for r in failures),'inconsistent failures')
                kept={s:[d for d in docs if (s,d) not in denied] for s,docs in m['sessions'].items()}
                papers={d:m['papers'][d] for docs in kept.values() for d in docs}
                require(papers,'no accepted papers')
                m=dict(m,papers=papers,sessions=kept)
                write(b/'exclusions.json',failures)
        if a.action=='prepare':prepare(b,m)
        elif a.action=='release':print(json.dumps(release(a,b)))
        elif a.action=='report':write(b/'report.json',report(b,m))
        else:
            results=validate(b,m,a)
            require(all(r['status']=='passed' for r in results),'unresolved submissions')
            if a.action=='merge':print(json.dumps(merge(b,m,results)))
        print(json.dumps(report(b,read(path) if path.exists() else m)))
