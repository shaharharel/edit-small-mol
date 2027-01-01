import csv,shutil,tempfile
from .config import Path,SOURCE,execute,require,sha,write,read
from .preparation import hashes,verify_files

def merge(b,m,checks):
    require(all(r['status']=='passed' for r in checks),'unresolved readings; see checks/')
    target=b/'release'
    receipts={r['answer']:r['sha256'] for r in checks}
    if target.exists():
        pinned=read(target/'receipt.json')
        require(pinned['answers']==receipts,'released answers changed')
        verify_files(target,pinned['files'])
        return pinned['counts']
    work=Path(tempfile.mkdtemp(dir=b,prefix='merge-'))
    tasks=work/'tasks'
    tasks.mkdir()
    with (work/'status.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames='archive paper passed warnings attempts model batch'.split())
        writer.writeheader()
        for r in checks:
            sid,doc=r['archive'],r['paper']
            out=work/'cohort/workspaces'/sid/'out'
            out.mkdir(exist_ok=True,parents=True)
            source=b/r['answer']
            require(sha(source)==r['sha256'],'changed after validation')
            shutil.copyfile(source,out/(doc+'__a.json'))
            flat=work/'_bt'/sid
            flat.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(source,flat/(doc+'__a.json'))
            shutil.copyfile(b/'readers'/sid/'tasks'/(doc+'.json'),tasks/(doc+'.json'))
            writer.writerow(dict(archive=sid,paper=doc,passed=True,warnings=r['warnings'],
                                 attempts=r['attempts'],model=','.join(r.get('models_served',[])) or 'unknown',batch=m['batch']))
    execute(work,SOURCE/'ingest.py','--cohort','cohort','--tasks',tasks,'--answer-key',b/'key.json',
            '--out','ingested','--batch',m['batch'],'--expect-papers',len(m['papers']),
            '--dedup-index',work/'dedup.json')
    execute(work,SOURCE/'build_tables.py','--cohort','_bt','--tasks',tasks,'--ingested','ingested',
            '--status-csv','status.csv','--out','tables','--batch',m['batch'])
    counts={}
    keys={'papers':'paper_id','episodes':'episode_uid','pairs':'pair_uid','readings':'reading_uid'}
    seen={}
    for p in (work/'tables').glob('*.csv'):
        with p.open() as f:
            rows=list(csv.DictReader(f))
        counts[p.stem]=len(rows)
        if p.stem in keys:
            seen[p.stem]={r[keys[p.stem]] for r in rows}
            require(len(seen[p.stem])==len(rows),'duplicate '+p.stem)
        if p.stem=='pairs':parents={r['episode_uid'] for r in rows}
    require(seen['papers']==set(m['papers']) and counts['readings']==len(checks),'lost paper/reading')
    require(parents<=seen['episodes'],'unknown episode')
    write(work/'receipt.json',dict(answers=receipts,files=hashes(work),counts=counts,protocol=m['protocol']))
    work.rename(target)
    return counts
