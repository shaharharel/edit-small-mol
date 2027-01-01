"""Run adapter-free controls with the same v5 validation trajectory and audit."""
import os,sys,json,hashlib,time,fcntl,signal
from pathlib import Path
import sarsmith_model
here=Path(__file__).resolve().parent
if (here/'round2_decode.py').exists():
    sarsmith_model.__path__.insert(0,str(here))
import torch
from sarsmith_model.backbone import load_backbone,load_tokenizer
from sarsmith_model.round2 import Arm
from sarsmith_model import round2_decode as decode
from validation20 import (panel,queries,limits_for,resolve,digest,check_runtime,
                          verify_saved,atomic,audit)

MATCH={'F1':'A1','F4':'A4','F5':'A5'}

class FrozenArm(Arm):
    def __post_init__(self):
        assert MATCH[self.name]==self.base
def run(base,name,modelpath,stage):
    assert stage in ('pilot','full')
    arm=FrozenArm(name,MATCH[name])
    root=base/'input'
    control,release=resolve(root,arm.mode,'production')
    assert not release.get("test_authorized")
    paths=base/'length-v5'
    folder=paths/name
    folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'worker.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest={n:h for h,n in (s.split() for s in (root/'dataset/SHA256SUMS').read_text().splitlines())}
    assert digest(root/'dataset/validation.parquet')==manifest['validation.parquet']
    rows=panel(queries(root,'qualification'))
    assert len(rows)==308 and max(map(lambda r:len(r['X']),rows[:8]))==743
    pin=hashlib.sha256(json.dumps(release['weights'],sort_keys=True).encode()).hexdigest()
    identity=dict(arm=name,matched=arm.mode,checkpoint=pin,adapter=None,validation=manifest['validation.parquet'],
        driver=digest(Path(__file__)),shared_driver=digest(here/'validation20.py'),decoder=digest(Path(decode.__file__)))
    gpu=torch.cuda.get_device_name()
    if stage=='pilot':
        assert 'A100' in gpu
        rows=rows[:8]
    else:
        receipt=json.loads((folder/'frozen_receipt.json').read_text())
        assert receipt['identity']==identity and receipt['checks']['passed'] and 'A100' in receipt['gpu']
        assert set(receipt['hashes'])=={r['query_id'] for r in rows[:8]}
        for q,h in receipt['hashes'].items():assert digest(folder/(q+'.json'))==h
    check_runtime(modelpath,folder,release,False,gpu)
    model=load_backbone(modelpath).eval()
    tok=load_tokenizer(modelpath)
    assert not getattr(model,'peft_config',None)
    assert all('lora_' not in k and not v.requires_grad for k,v in model.named_parameters())
    atomic(folder/('launch-'+str(time.time_ns())+'.json'),dict(identity=identity,stage=stage,gpu=gpu,job=os.getenv('SLURM_JOB_ID')))
    call=decode.hf_call(model,tok,arm)
    stop=[]
    signal.signal(signal.SIGUSR1,lambda *_:stop.append(True))
    docs=[]
    for i,row in enumerate(rows,1):
        if stop:return 75
        decode.LIMITS.update(limits_for(row['X']))
        path=folder/(row['query_id']+'.json')
        d=json.loads(path.read_text()) if path.exists() else decode.own(paths,arm,row,pin,call,20)
        verify_saved(d,arm,row,pin,tok,20)
        assert d['inputs']=={k:row[k] for k in 'XG'}
        for z in d['calls'].values():
            assert all(row[k] in z['prompt'] for k in 'XG')
        d['decode']['limits']=dict(decode.LIMITS)
        docs.append(d)
        print(name,i,path.stem,torch.cuda.max_memory_allocated(),flush=True)
        if i in (8,308):
            result=audit(docs,control)
            atomic(folder/('panel.json' if i==8 else 'qualification.json'),result)
            if not result['passed']:return 42
            if stage=='pilot':
                hashes={d['query_id']:digest(folder/(d['query_id']+'.json')) for d in docs}
                atomic(folder/'frozen_receipt.json',dict(identity=identity,checks=result,hashes=hashes,gpu=gpu))
    return 0

if __name__=='__main__':sys.exit(run(Path(sys.argv[1]),*sys.argv[2:]))
