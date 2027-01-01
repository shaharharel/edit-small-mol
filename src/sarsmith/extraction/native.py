"""Native team handoff. Caller holds the exclusive batch lock."""
import uuid,time,shutil
from .config import require,write,read,sha
from .preparation import verify_files
from .readers import check

def handoff(b,m,a):
    ready=read(b/'ready.json')
    require(sha(b/'manifest.json')==ready['manifest'] and sha(b/'key.json')==ready['key'],'registry drift')
    verify_files(b/'inputs',ready['inputs'])
    path=b/'native.json'
    ledger=read(path) if path.exists() else {}
    active={k:v[-1] for k,v in ledger.items() if v[-1]['state']=='assigned'}
    def workspace(sid):
        ws=b/'readers'/sid
        verify_files(ws,read(b/'inputs'/(sid+'.json')))
        return ws
    def todo(sid):
        return [d for d in m['sessions'][sid] if not any(
            h.get('results',{}).get(d)=='passed' for h in ledger.get(sid,[]))]
    if a.action=='claim':
        jobs={}
        for sid in m['sessions']:
            if len(active)+len(jobs)>=a.workers:break
            if sid in active or len(ledger.get(sid,[]))>=a.attempts:continue
            docs=todo(sid)
            if not docs:continue
            ws=workspace(sid)
            require(all(not (ws/'answers'/(d+'.json')).exists() for d in docs),'untracked answer')
            token=uuid.uuid4().hex
            row=dict(state='assigned',token=token,owner=a.owner,started=time.time(),docs=docs,
                     workspace=str(ws),backend=m['reader'],requested=m['model'])
            ledger.setdefault(sid,[]).append(row)
            jobs[sid]=row
        write(path,ledger)
        return dict(new=jobs,already_assigned=active)
    if a.action=='collect':
        found=[s for s,r in active.items() if r['token']==a.token]
        require(len(found)==1,'unknown or closed assignment')
        sid=found[0]
        row=active[sid]
        ws=workspace(sid)
        n=len(ledger[sid])
        results={}
        for d in row['docs']:
            attempt=b/'attempts'/sid/d/f'try-{n:04}'
            answer=ws/'answers'/(d+'.json')
            saved=attempt/'response.json'
            runtime=attempt/'runtime.json'
            if not runtime.exists():
                write(runtime,dict(requested=m['model'],worker=a.worker,evidence=a.evidence,
                      models_served=[a.observed_model] if a.observed_model else []))
            if answer.exists() and not saved.exists():
                attempt.mkdir(parents=True,exist_ok=True)
                temporary=attempt/'pending'
                shutil.copyfile(answer,temporary)
                temporary.replace(saved)
            if answer.exists():require(sha(answer)==sha(saved),'worker still writing')
            result=check(saved,ws/'tasks'/(d+'.json'))
            if result['status']=='passed':require(answer.exists(),'missing accepted file')
            elif answer.exists():answer.unlink() # byte-identical archival copy retained
            result.update(read(runtime),archive=sid,paper=d,attempts=n,answer=str(answer.relative_to(b)))
            write(attempt/'result.json',result)
            write(b/'checks'/sid/(d+'.json'),result)
            results[d]=result['status']
        row.update(state='closed',finished=time.time(),worker=a.worker,results=results)
        write(path,ledger)
        return row
    require(not active and all(not todo(s) for s in m['sessions']),'native readings outstanding')
    for sid,docs in m['sessions'].items():
        for d in docs:
            receipt=read(b/'checks'/sid/(d+'.json'))
            require(receipt['status']=='passed' and sha(b/'readers'/sid/'answers'/(d+'.json'))==receipt['sha256'],'accepted answer drift')
