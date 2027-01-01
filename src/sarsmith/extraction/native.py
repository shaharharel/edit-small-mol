"""Persistent native-agent handoff. All mutations run under the batch lock."""
import uuid,time,shutil,os,tempfile,subprocess,shlex
from .config import HERE,ROOT,Path,require,write,read,sha
from .preparation import verify_files,hashes
from .readers import check
from .source_review import reconcile
from .briefs import claude,gpt

def assignment(b,m,sid,docs,key,n):
    source=b/'readers'/sid
    verify_files(source,read(b/'inputs'/(sid+'.json')))
    ws=b/'work'/key
    ws.mkdir(parents=True,mode=0o700)
    for folder in ('answers','reports','pages','pdfs','tasks'):(ws/folder).mkdir()
    for folder in ('instructions','tools'):shutil.copytree(source/folder,ws/folder)
    shutil.copyfile(source/'START_HERE_EXTRACTOR.md',ws/'START_HERE_EXTRACTOR.md')
    (ws/'ASSIGNMENT.md').write_text('# Your papers\n\n'+''.join(f'- `{d}`\n' for d in docs))
    for d in docs:
        f=source/'tasks'/(d+'.json')
        shutil.copyfile(f,ws/'tasks'/f.name)
        filename=read(f)['source_pdf']
        require(Path(filename).name==filename,'invalid PDF')
        shutil.copyfile(source/'pdfs'/filename,ws/'pdfs'/filename)
        if (source/'pages'/d).exists():shutil.copytree(source/'pages'/d,ws/'pages'/d)
    if m['reader']=='claude':
        (ws/'EXTRACTOR_BRIEF.md').write_bytes(claude(ws))
    else:
        (ws/'EXTRACTOR_BRIEF.md').write_text(gpt(sorted(docs)[0],1,1,''))
    return ws

def handoff(b,m,a):
    ready=read(b/'ready.json')
    require(sha(b/'manifest.json')==ready['manifest'] and sha(b/'key.json')==ready['key'],'registry drift')
    path=b/'native.json'
    ledger=read(path) if path.exists() else {}
    now=time.time()
    lease=m.get('lease_seconds',3600)
    active={k:v[-1] for k,v in ledger.items() if v[-1]['state']=='assigned'}
    def exhausted(sid,d):
        return sum(h.get('attempt_counts',{}).get(d,1) for h in ledger.get(sid,[]) if d in h['docs'])>=m['attempts']
    def todo(sid):
        return [d for d in m['sessions'][sid] if not any(
            h.get('results',{}).get(d)=='passed' for h in ledger.get(sid,[]))]
    def seal(sid,expired=False,preview=False):
        row=active[sid]
        ws=Path(row['workspace'])
        require(ws==b/'work'/row['token'] and not ws.is_symlink(),'workspace drift')
        for part in ('answers','reports','tasks','pdfs','tools','instructions','pages'):
            require((ws/part).is_dir() and not (ws/part).is_symlink(),'linked subdirectory')
        verify_files(ws,row['inputs'])
        results={}
        for d in row['docs']:
            n=len(ledger[sid])
            attempt=b/'attempts'/sid/d/f'try-{n:04}'
            answer=ws/'answers'/(d+'.json')
            task=b/'readers'/sid/'tasks'/(d+'.json')
            require(not answer.parent.is_symlink() and not answer.is_symlink(),'linked answer')
            def worker_verdict(result):
                # A native Codex lane records each turn outside the worker workspace.
                lane=b/'ledger'/row['token']
                if m['reader']=='gpt' and lane.is_dir() and result['status']=='passed':
                    receipt=lane/(d+'.json')
                    if receipt.exists() and read(receipt).get('sha256')==result['sha256']:
                        turn=read(receipt)['attempt']
                        result=reconcile(result,ws/'reports'/d/f'attempt_{turn}.txt')
                    else:
                        result.update(status='incomplete',checker_status='passed',
                                      reason='No final worker receipt for this answer hash')
                return result
            if preview:
                results[d]=worker_verdict(check(answer,task))['status']
                continue
            saved=attempt/'response.json'
            if answer.exists() and not saved.exists():
                require(answer.is_file() and answer.stat().st_nlink==1,'unsafe output')
                attempt.mkdir(parents=True,exist_ok=True)
                temporary=attempt/'pending'
                shutil.copyfile(answer,temporary)
                require(sha(answer)==sha(temporary),'worker still writing')
                temporary.replace(saved)
            result=check(saved,task)
            result=worker_verdict(result)
            meta=ws/'answers'/(d+'.meta.json')
            if result['status']=='passed':
                try:
                    require(meta.is_file() and not meta.is_symlink() and isinstance(read(meta),dict),'missing sidecar')
                    shutil.copyfile(meta,attempt/meta.name)
                except (ValueError,UnicodeError):
                    result.update(status='invalid',detail='Missing or malformed sidecar')
            if result['status']=='passed':
                target=task.parents[1]/'answers'/answer.name
                if target.exists():require(sha(target)==sha(saved),'accepted answer conflict')
                else:
                    tmp=target.with_suffix('.tmp')
                    shutil.copyfile(saved,tmp)
                    tmp.replace(target)
            meta_receipt=b/'ledger'/row['token']/(d+'.json')
            turns=read(meta_receipt)['attempt'] if meta_receipt.exists() else 1
            row.setdefault('attempt_counts',{})[d]=turns
            used=sum(h.get('attempt_counts',{}).get(d,1) for h in ledger[sid] if d in h['docs'])
            runtime=dict(requested=m['model'],worker=row['owner'],evidence=None if expired else a.evidence,
                         models_served=[a.observed_model] if not expired and a.observed_model else [])
            write(attempt/'runtime.json',runtime)
            result.update(runtime,archive=sid,paper=d,attempts=used,answer=str(Path('readers')/sid/'answers'/answer.name))
            write(attempt/'result.json',result)
            write(b/'checks'/sid/(d+'.json'),result)
            results[d]=result['status']
        if not preview:
            row.update(state='expired' if expired else 'closed',finished=now,results=results)
            write(path,ledger)
            del active[sid]
        return results
    if a.action in ('resume','claim'):
        for sid,r in list(active.items()):
            if r['until']<=now:seal(sid,expired=True)
        if a.action=='resume':
            return dict(active=len(active),remaining=sum(len(todo(s)) for s in m['sessions']),
                        exhausted=sum(bool(todo(s)) and s not in active and all(exhausted(s,d) for d in todo(s)) for s in m['sessions']))
        require(a.owner,'--owner required')
        if any(r['owner']==a.owner for r in active.values()):raise ValueError('worker already owns a live claim')
        if len(active)>=m['workers']:return dict(state='at capacity')
        for sid in m['sessions']:
            if sid in active or len(ledger.get(sid,[]))>=m['attempts']:continue
            docs=[d for d in todo(sid) if not exhausted(sid,d)]
            if not docs:continue
            if any(old['owner']==a.owner for history in ledger.values() for old in history):
                raise ValueError('fresh owner and context required')
            token=uuid.uuid4().hex
            index=b/'inputs'/(sid+'.json')
            require(sha(index)==ready['inputs'][index.name],'workspace index drift')
            ws=assignment(b,m,sid,docs,token,len(ledger.get(sid,[])))
            row=dict(state='assigned',token=token,owner=a.owner,started=now,docs=docs,
                     workspace=str(ws),until=now+lease,inputs=hashes(ws))
            ledger.setdefault(sid,[]).append(row)
            write(path,ledger)
            return {k:row[k] for k in ('state','workspace','until','token')}
        return dict(state='no eligible work')
    if a.action in ('collect','heartbeat','validate','turn') and a.token:
        found=[s for s,r in active.items() if r['token']==a.token and r['owner']==a.owner]
        require(len(found)==1,'wrong owner or stale assignment')
        sid=found[0]
        require(active[sid]['until']>now,'expired assignment, run resume')
        if a.action=='turn':
            docs=sorted(active[sid]['docs'])
            require(m['reader']=='gpt' and 1<=a.position<=len(docs) and 1<=a.attempt<=3,'invalid GPT turn')
            ws=Path(active[sid]['workspace'])
            doc=docs[a.position-1]
            prev=''
            if a.attempt>1:
                prevfile=ws/'reports'/doc/f'attempt_{a.attempt-1}.txt'
                require(prevfile.resolve().is_relative_to(ws) and prevfile.is_file(),'missing checker evidence')
                prev=prevfile.read_text()
            return dict(prompt=gpt(doc,a.position,a.attempt,prev))
        if a.action=='heartbeat':
            active[sid]['until']=now+lease
            write(path,ledger)
            return dict(until=now+lease)
        return seal(sid,preview=a.action=='validate')
    require(not active,'active native readings')
    excluded=[]
    for sid in m['sessions']:
        for doc in todo(sid):
            require(exhausted(sid,doc) and getattr(a,'accepted_only',False),'unresolved readings')
            excluded.append(read(b/'checks'/sid/(doc+'.json')))
    for sid,docs in m['sessions'].items():
        for d in docs:
            if d in todo(sid):continue
            receipt=read(b/'checks'/sid/(d+'.json'))
            require(receipt['status']=='passed' and sha(b/'readers'/sid/'answers'/(d+'.json'))==receipt['sha256'],'accepted answer drift')

    return excluded

def launch(b,m):
    """Prepare an empty coordinator project. Never run or authenticate an LLM here."""
    require((b/'ready.json').exists(),'preparation incomplete')
    coordinator=b/'coordinator'
    coordinator.mkdir(mode=0o700,exist_ok=True)
    for parent in [coordinator,*coordinator.parents]:
        if parent==Path.home():break
        for name in ('CLAUDE.md','AGENTS.md','.mcp.json','.claude','.codex'):
            require(not (parent/name).exists(),'instruction-bearing ancestor '+str(parent))
    import sys
    wrapper=coordinator/'extract'
    wrapper.write_text('#!/bin/sh\nset -eu\naction=$1; shift\n'+
        'PYTHONPATH='+shlex.quote(str(ROOT/'src'))+' exec '+shlex.quote(sys.executable)+
        ' -m sarsmith.extraction "$action" --batch '+m['batch']+' --root '+shlex.quote(str(b.parent))+' "$@"\n')
    wrapper.chmod(0o700)
    shutil.copyfile(HERE/'COORDINATE.md',coordinator/'COORDINATE.md')
    instruction='Read COORDINATE.md. Maintain up to '+str(m['workers'])+' fresh native readers until completion.'
    if m['reader']=='claude':
        from .config import record_runtime
        exe=record_runtime(b,m)
        cmd=['env','-u','ANTHROPIC_API_KEY','-u','ANTHROPIC_AUTH_TOKEN','-u','CLAUDE_CONFIG_DIR','-u','CLAUDE_CODE_OAUTH_TOKEN',exe,'--effort','high','--safe-mode','--strict-mcp-config','--disable-slash-commands','--tools','Agent,Bash,Read,Write,Edit,Glob,Grep','--model',m['model'],instruction]
    else:
        cmd=['env','-u','OPENAI_API_KEY','codex','--ignore-user-config','--model',m['model'],instruction]
    return dict(cwd=str(coordinator),command='cd '+shlex.quote(str(coordinator))+' && '+shlex.join(cmd))
