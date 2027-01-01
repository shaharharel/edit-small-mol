"""Separate technical gate for synthetic-clause experiments."""
from d2_release import local,paths,sha,gcp,submit
import json,math,time,traceback,fcntl

def control(name):
    result=gcp('a',f"""set -eu;cd /mnt/aigpu/be/wave_1231
if ! test -e {name.lower()}-frozen19.exit;then echo pending;exit;fi
test "$(cat {name.lower()}-frozen19.exit)" = 0
cat qa-03/{name}-frozen19/*/*.json""")
    if result.strip()=='pending':return
    values=json.loads('['+result.strip().replace('}{','},{')+']')
    return values

def gate(name,values):
    src=local/(name+'.metrics.jsonl')
    data=list(map(json.loads,src.read_text().splitlines()))
    events=lambda key:[r for r in data if r['event']==key]
    dest,_=paths(name)
    doc=json.loads((dest/'candidate.json').read_text())
    assert doc['negative_hash']==data[0]['identity']['aux']
    pairs=[r for r in map(json.loads,(dest/'input/reciprocal.jsonl').read_text().splitlines()) if r['arm']==name]
    held={p['anchor'] for p in pairs if p['heldout']}
    train={p['anchor'] for p in pairs if not p['heldout']}
    assert len(held)==len(values) and held=={r['anchor'] for r in values} and not held & train
    assert all(math.isfinite(r[k]) for k in ['correct_nll','wrong_nll'] for r in values)
    assert [r['step'] for r in events('restored')]==[12,37,62,87,112]
    updates=events('update')
    assert [r['step'] for r in updates]==list(range(1,113))
    for r in updates:
        p=r['paired']
        assert p['anchor'] in train and 0<r['grad_norm']<float('inf')
        assert abs(max(0,.1+p['correct_nll']-p['wrong_nll'])-p['margin'])<1e-5
    active=sum(r['paired']['active'] for r in updates)
    assert 0<active<=112
    assert len(events('generated'))==3 and all(len(r['attempts'])==2 and all(x['status']=='ok' for x in r['attempts']) for r in events('generated'))
    return dict(synthetic=True,control='backbone, adapters disabled',held=len(held),train=len(train),
        preferred=sum(r['correct_nll']<r['wrong_nll'] for r in values),active=active,steps=112,
        development_sha=sha(src),checkpoint=events('restored')[-1]['sha'])

if __name__=='__main__':
    with (local/'crelease.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            pending=[n for n in ('C1','C2') if not (local/(n.lower()+'.job')).exists()]
            if not pending:break
            for n in pending:
                try:
                    f=local/(n+'.frozen.json')
                    values=json.loads(f.read_text()) if f.exists() else control(n)
                    if values is None:continue
                    ev=gate(n,values)
                    if not f.exists():f.write_text(json.dumps(values))
                    print(time.ctime(),n,ev,flush=True)
                    submit(ev,n)
                except Exception:traceback.print_exc()
            time.sleep(120)
