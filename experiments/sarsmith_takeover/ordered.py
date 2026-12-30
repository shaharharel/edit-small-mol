"""Common input, immutable slot budget and shard ownership for the existing adapters."""
import os,json,hashlib,fcntl
from pathlib import Path
locks=[]
def job(name):
    if 'SAR_SHARD' not in os.environ:
        return Path('validation')/name,Path('validation_inputs.jsonl').read_text().splitlines(),20 if name in ('M3','M5') else 2
    p=Path('release')/(name+'.json')
    release=json.loads(p.read_text())
    assert hashlib.sha256(p.read_bytes()).hexdigest()==os.environ['SAR_RELEASE']
    assert release['model']==name and release['qualified'] and release['sealed'] and release['protocol_frozen']
    gpu=__import__('torch').cuda.get_device_name(0).upper()
    assert any(x in gpu for x in ('A100','L40S','RTX 6000','RTX PRO 6000')) and not any(x in gpu for x in ('B200','H100','H200'))
    inputs=Path('test_XG.jsonl')
    assert hashlib.sha256(inputs.read_bytes()).hexdigest()=='c78de1ca0d2871d570768d37e97173d557826acc5ce5333064360f67836298ca'
    lines=inputs.read_text().splitlines()
    assert len(lines)==520 and len({json.loads(l)['query_id'] for l in lines})==520
    assert all(set(json.loads(l))=={'query_id','parent_smiles','goal_text'} for l in lines)
    n=int(os.environ['SAR_SHARD'])
    lo,hi=release['shards'][n]
    assert 0<=lo<hi<=520 and sum([list(range(*s)) for s in release['shards']],[])==list(range(520))
    out=Path('sealed')/name
    out.mkdir(mode=0o700,parents=True,exist_ok=True)
    lock=(out/(str(n)+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    locks.append(lock)
    return out,lines[lo:hi],20
