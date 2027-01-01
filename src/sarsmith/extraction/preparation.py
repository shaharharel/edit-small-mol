import shutil,tempfile
from .config import DB,HERE,X,SOURCE,BUNDLE,execute,read,require,sha,write

def build(work,papers):
    pdfs=work/'pdfs'
    pdfs.mkdir()
    for doc,r in papers.items():
        pdf=shutil.copyfile(r['pdf'],pdfs/r['pdf'].split('/')[-1])
        require(sha(pdf)==r['sha256'],'PDF drift '+doc)
    execute(work,X/'v9/build_v9_tasks.py','--pdfs',pdfs,'--out','raw','--key-out','key.json','--chembl-db',DB)
    execute(work,SOURCE/'packet_repair.py','--tasks','raw','--pdf-root',pdfs,'--out','repaired',
            '--report','repair.json','--guard-report','guard.json','--keep-original','usable','--no-benchmark')
    execute(work,HERE/'packet.py',SOURCE,'--scan','repaired','--annotate-out','tasks','--render-lost',
            '--out','render.json','--cache-dir',work/'pages')
    require({p.stem for p in (work/'tasks').glob('*.json')}==set(papers),'missing or extra packets')
    for doc,r in papers.items():
        task=read(work/'tasks'/(doc+'.json'))
        require(task['doi']==r['doi'] and task['task_id']==doc and 'page_evidence' in task,'packet mismatch')
        for dr in task['page_evidence']['render_directives']:
            path=work/dr['render']['path']
            require(path.resolve().parent==work/'pages'/doc and path.is_file(),'missing page '+doc)

def hashes(folder):
    return {str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob('*')) if p.is_file()}

def verify_files(folder,index):
    for name,h in index.items():
        p=folder/name
        require(p.resolve().is_relative_to(folder) and sha(p)==h,'evidence changed '+str(p))

def prepare(b,m):
    # Build atomic, restartable groups. Never share answer keys with the readers.
    if (b/'ready.json').exists():
        ready=read(b/'ready.json')
        require(sha(b/'manifest.json')==ready['manifest'] and sha(b/'key.json')==ready['key'],'sealed batch drift')
        verify_files(b/'inputs',ready['inputs'])
    keys={}
    lookup={}
    names=sorted(m['papers'])
    for i in range(0,len(names),25):
        group=names[i:i+25]
        shard=b/'shards'/str(i)
        shard.parent.mkdir(exist_ok=True)
        if not shard.exists():
            tmp=type(b)(tempfile.mkdtemp(dir=shard.parent))
            build(tmp,{k:m['papers'][k] for k in group})
            write(tmp/'hashes.json',hashes(tmp))
            tmp.rename(shard)
        verify_files(shard,read(shard/'hashes.json'))
        keys.update(read(shard/'key.json'))
        lookup.update(dict.fromkeys(group,shard))
    require(set(keys)=={d[4:] for d in names},'incomplete answer key')
    write(b/'key.json',keys)
    for sid,docs in m['sessions'].items():
        workspace=b/'readers'/sid
        workspace.parent.mkdir(exist_ok=True)
        index=b/'inputs'/(sid+'.json')
        if workspace.exists():
            verify_files(workspace,read(index))
            continue
        tmp=type(b)(tempfile.mkdtemp(dir=workspace.parent))
        for sub in ('tasks','pdfs','instructions','pages','tools'):
            (tmp/sub).mkdir()
        for f in ('RULES.md','DISPATCH_BRIEF.md','CLARIFICATIONS.md','check_my_submission.py'):
            shutil.copyfile(BUNDLE/f,tmp/('tools' if f.endswith('py') else 'instructions')/f)
        shutil.copyfile(HERE/'START_HERE_EXTRACTOR.md',tmp/'START_HERE_EXTRACTOR.md')
        for doc in docs:
            src=lookup[doc]
            task=src/'tasks'/(doc+'.json')
            pdf=src/'pdfs'/read(task)['source_pdf']
            shutil.copyfile(task,tmp/'tasks'/task.name)
            shutil.copyfile(pdf,tmp/'pdfs'/pdf.name)
            if (src/'pages'/doc).exists():shutil.copytree(src/'pages'/doc,tmp/'pages'/doc)
        write(index,hashes(tmp))
        (tmp/'answers').mkdir()
        tmp.rename(workspace)
    write(b/'ready.json',{'key':sha(b/'key.json'),'manifest':sha(b/'manifest.json'),'inputs':hashes(b/'inputs')})
