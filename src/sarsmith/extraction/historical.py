"""Stage a private copy of the archived GPT-3K scheduler. No reader loop here."""
import os, shutil, subprocess, sys, tempfile
from .config import HERE,Path,read,write,sha,require
from .preparation import verify_files
from .readers import check

SOURCE=HERE/'frozen/gpt3k'

def stage(b,m):
    require(m['reader']=='gpt' and m['model']=='gpt-6.1-terra' and m['attempts']==3,'historical model/retry mismatch')
    require(sys.platform=='darwin' and shutil.which('sandbox-exec') and shutil.which('codex'),'original macOS tools required')
    require(not (b/'native.json').exists(),'previous native ownership')
    ready=read(b/'ready.json')
    require(sha(b/'manifest.json')==ready['manifest'] and sha(b/'key.json')==ready['key'],'batch drift')
    verify_files(b/'inputs',ready['inputs'])
    root=b/'gpt3k'
    work=root/'work'
    admin=work/'coordinator'
    admin.mkdir(parents=True,exist_ok=True)
    marker=root/'isolation.json'
    if not marker.exists():
        require(not (work/'results').exists(),'missing original session directory')
        write(marker,dict(path=tempfile.mkdtemp(prefix='sarsmith-gpt.',dir='/private/tmp')))
    tmp=Path(read(marker)['path'])
    require(tmp.parent==Path('/private/tmp') and tmp.name.startswith('sarsmith-gpt.') and
            tmp.is_dir() and not tmp.is_symlink() and tmp.stat().st_uid==os.getuid() and
            not tmp.stat().st_mode & 0o077,'missing private session directory; do not restart')
    for line in (SOURCE/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split()
        require(sha(SOURCE/name)==digest,'historical source drift')
    def pin(path,content):
        if not path.exists():path.write_bytes(content)
        require(not path.is_symlink() and path.read_bytes()==content,'runtime configuration drift')
    pin(admin/'isolation.py',(SOURCE/'isolation.py').read_bytes().replace(b'/private/tmp/readings.ZY1qTkaH',os.fsencode(tmp)))
    # Identical session(), execute(), check(), stop and retry logic. Configure the
    # concurrency and omit the hardcoded 630-session incident-specific export.
    code=(SOURCE/'production.py').read_text()
    code=code.replace('range(20)',f'range({int(m["workers"])})').replace("  sp.run([sys.executable,str(admin/'collect.py')],check=True)","  # Export through the batch registry.")
    pin(admin/'production.py',code.encode())
    for i in [3,4]:
        path=work/f'pause_history_{i}.json'
        if not path.exists():write(path,{'time':'','origin':'no previous suspension'})
    ids=list(m['sessions'])
    batches={f'batch_{i//90+1}':{'sessions':ids[i:i+90]} for i in range(0,len(ids),90)}
    if not (root/'BATCHES.json').exists():write(root/'BATCHES.json',batches)
    require(read(root/'BATCHES.json')==batches,'membership drift')
    for sid,docs in m['sessions'].items():
        require(Path(sid).name==sid and sid.startswith(m['batch'].lower()+'_') and len(docs)==5,'requires five papers per original session')
        dst=tmp/sid
        home=tmp/('home'+sid)
        index=read(b/'inputs'/(sid+'.json'))
        src=b/'readers'/sid
        verify_files(src,index)
        started=(work/'results'/sid/'session.json').exists()
        if not dst.exists():
            require(not started and not any((src/'answers').iterdir()),'missing session or pre-existing answers')
            shutil.copytree(src,dst)
            (dst/'reports').mkdir(exist_ok=True)
        require(not dst.is_symlink() and not home.is_symlink(),'linked session')
        pin(dst/'ASSIGNMENT.md',('# Your papers\n\n'+''.join(f'- `{d}`\n' for d in sorted(docs))).encode())
        verify_files(dst,index)
        require({f.stem for f in (dst/'tasks').glob('*.json')}==set(docs),'paper mismatch')
        if started and read(work/'results'/sid/'session.json').get('session'):
            require((home/'sessions').is_dir(),'missing original session history')
        home.mkdir(exist_ok=True,mode=0o700)
        (home/'tmp').mkdir(exist_ok=True)
        auth=home/'auth.json'
        original=Path.home()/'.codex/auth.json'
        require(original.is_file(),'Codex subscription sign-in required')
        if not auth.is_symlink():auth.symlink_to(original)
        require(auth.resolve()==original.resolve(),'wrong auth link')
    # Do not silently restart a live or interrupted Codex turn.
    for p in (work/'results').glob('*/checkpoints/*.json'):
        record=read(p)
        if not record.get('complete'):
            require(all(turn.get('end') for turn in record['turns']),
                    'in-flight turn needs original session reconciliation: '+str(p))
    return admin

def reconcile(b,m):
    work=b/'gpt3k/work'
    failed=[]
    for sid,docs in m['sessions'].items():
        src=work/'results'/sid
        require(read(src/'session.json').get('ended'),'unfinished historical session')
        for doc in docs:
            j=read(src/'checkpoints'/(doc+'.json'))
            require(j['complete'] and j['paper']==doc and j['archive']==sid,'checkpoint mismatch')
            if not j.get('passed'):
                failed.append(j)
                continue
            f=src/'answers'/(doc+'.json')
            ws=b/'readers'/sid
            result=check(f,ws/'tasks'/f.name)
            require(result['status']=='passed','historical checker disagreement')
            dest=ws/'answers'/f.name
            if not dest.exists():shutil.copyfile(f,dest)
            require(sha(f)==sha(dest),'different saved submission')
            result.update(archive=sid,paper=doc,answer=str(dest.relative_to(b)),attempts=j['attempts'],
                          models_served=[j['model']],evidence=str(src/'session.json'))
            write(b/'checks'/sid/f.name,result)
    return failed

def run(b,m):
    from .cli import lock
    from .config import record_runtime
    with lock(b):
        exe=record_runtime(b,m)
        env=dict(os.environ,PATH=str(Path(exe).parent)+os.pathsep+os.environ["PATH"])
        admin=stage(b,m)
        require(not (admin.parent/'PAUSED.json').exists(),'inspect historical pause before resuming')
        subprocess.run([sys.executable,'-Bu',str(admin/'production.py')],cwd=admin,check=True,env=env)
        require(not (admin.parent/'PAUSED.json').exists(),'historical coordinator paused')
        failures=reconcile(b,m)
        write(admin.parent/'failed-readings.json',failures)
