"""Keep the changed sampling sensitivity arm outside the matched v5 comparison."""
from v20_score import (BASE, pd, queries, references, LIMITS, load_tokenizer, measure,
                       verify_saved, FrozenArm, MATCH, limits_for, torch, json, Path, hashlib)
from v20_dispatch import HOST,V
import subprocess,time,fcntl,traceback
import numpy as np
import sys
from sarsmith_model.round2 import Arm

def refresh(base,tok,expected,refs,plans):
    for job in ([base/(a+'.job') for a in sys.argv[1:]] if sys.argv[1:] else base.glob('F*.job')):
        a=job.stem
        assert (a in MATCH or a=='A3') and (a=='F4' or job.read_text().strip().isdigit())
        src=base/a
        receipt=json.loads((src/'study.json').read_bytes())
        assert receipt['checks']['passed'] and receipt['protocol']=='suffix-v7'
        pin=receipt['checkpoint']
        arm=Arm('A3') if a=='A3' else FrozenArm(a,MATCH[a])
        remote=V+'/../expansion17/suffix-v7/'+a+'/'
        if a!='F4':subprocess.run(['rsync','-at','--ignore-existing','--include=*.json','--exclude=*',HOST+':'+remote,str(src)+'/'],check=True,timeout=150)
        rows=[]
        cache=base/'scores'/a
        cache.mkdir(exist_ok=True,parents=True)
        for q,row in expected.items():
            f=src/(q+'.json')
            if not f.exists():continue
            content=f.read_bytes()
            sha=hashlib.sha256(content).hexdigest()
            if q in receipt['hashes']:assert receipt['hashes'][q]==sha
            path=cache/(sha+'.json')
            if not path.exists():
                d=json.loads(content)
                LIMITS.update(limits_for(row['X']))
                verify_saved(d,arm,row,pin,tok,20)
                data=list(measure(d,refs[q],plans[q]))
                tmp=path.with_suffix('.tmp')
                tmp.write_text(json.dumps(data,default=lambda v:v.item()))
                tmp.replace(path)
            data=json.loads(path.read_bytes())
            assert [r['K'] for r in data]==[1,2,5,10,20]
            assert all(r['model']==a and r['query']==q and r['checkpoint']==pin for r in data)
            rows.extend(data)
        scores=pd.DataFrame(rows)
        result=scores.groupby('K').mean(numeric_only=True)
        result['queries']=scores['query'].nunique()
        result['protocol']='suffix-v7 sensitivity only'
        result.to_csv(base/(a+'.csv'))
        print(time.ctime(),a,len(rows)//5,flush=True)

if __name__=='__main__':
    base=BASE/'expansion17/expand-v7'
    lock=(base/('scores'+'-'.join(sys.argv[1:])+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(2)
    tok=load_tokenizer(str(next(Path.home().glob('.cache/huggingface/hub/models--OpenDFM--ChemDFM-v2.0-14B/snapshots/b3b1d21*'))))
    expected={r['query_id']:r for r in queries(BASE.parent,'qualification')}
    refs=references()
    v=pd.read_parquet(BASE.parent/'dataset/validation.parquet')
    plans={q:list(zip(g.H,g.S)) for q,g in v[v.core].drop_duplicates(['prompt_group_M2','episode_uid','H','S']).groupby('prompt_group_M2')}
    assert set(refs)==set(plans)==set(expected) and len(expected)==308
    while True:
        try:refresh(base,tok,expected,refs,plans)
        except Exception:traceback.print_exc()
        time.sleep(240)
