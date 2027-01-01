"""Separate validation-only sensitivity arm. Preserve every v5 prediction."""
from frozen_wave import *
from expand19 import wrap, build_arm, MODULES

def verify_panel(folder,root,name,tok):
    control,release=resolve(root,MATCH.get(name,name),'production')
    assert name in MATCH or name=='A3'
    arm=control if name=='A3' else FrozenArm(name,MATCH[name])
    assert not release.get('test_authorized')
    receipt=json.loads((folder/'study.json').read_bytes())
    assert receipt['driver']==digest(here/'expand19.py') and 'A100' in receipt['gpu']
    assert receipt['protocol']=='suffix-v7' and receipt['eligibility']=='len(X)>256'
    pin=hashlib.sha256(json.dumps(release['weights'],sort_keys=True).encode()).hexdigest()
    if name=='A3':
        src=root.parent.parent/'production'/name
        meta=json.loads((src/'complete.json').read_bytes())
        pin=digest(src/'best.pt')
        assert pin==meta['checkpoint'] and meta['identity']['arm']==vars(arm)
    assert pin==receipt['checkpoint']
    rows=panel(queries(root,'qualification'))
    assert len(rows)==308 and set(receipt['hashes'])=={r['query_id'] for r in rows[:16]}
    docs=[]
    for r in rows[:16]:
        q=r['query_id']
        f=folder/(q+'.json')
        assert digest(f)==receipt['hashes'][q]
        doc=json.loads(f.read_bytes())
        decode.LIMITS.update(limits_for(r['X']))
        verify_saved(doc,arm,r,pin,tok,20)
        assert doc['inputs']=={k:r[k] for k in 'XG'}
        docs.append(doc)
    result=audit(docs,control)
    assert result==receipt['checks'] and result['passed']
    return rows,docs,arm,control,release,pin

def validate(base,name,path):
    root=base/'input'
    folder=base/'suffix-v7'/name
    lock=(folder/'worker.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stop=[]
    signal.signal(signal.SIGUSR1,lambda *_:stop.append(True))
    tok=load_tokenizer(path)
    rows,docs,arm,control,release,pin=verify_panel(folder,root,name,tok)
    check_runtime(path,folder,release,False,torch.cuda.get_device_name())
    if name=='A3':
        src=base.parent/'production'/name

        meta=json.loads((src/'complete.json').read_text())
        pin=digest(src/'best.pt')
        assert pin==meta['checkpoint']
        state=torch.load(src/'best.pt',map_location='cpu',weights_only=True)
        assert state['identity']==meta['identity'] and state['identity']['arm']==vars(arm)
        model,tok,_=build_arm(path,['shared'],32,64,.05,MODULES,checkpointing=False,verbose=False)
        params={k:p for k,p in model.named_parameters() if 'lora_' in k}
        assert params.keys()==state['params'].keys()
        with torch.no_grad():
            for k,p in params.items():p.copy_(state['params'][k])
        model.eval()
    else:
        model=load_backbone(path).eval()
        assert not getattr(model,'peft_config',None)
        assert all('lora_' not in k and not v.requires_grad for k,v in model.named_parameters())
    call=decode.hf_call(model,tok,arm)
    for r in rows[16:]:
        if stop:return 75
        q=r['query_id']
        f=folder/(q+'.json')
        decode.LIMITS.update(limits_for(r['X']))
        if f.exists():
            d=json.loads(f.read_bytes())
        elif len(r['X'])>256:
            original=wrap(model)
            try:d=decode.own(folder.parent,arm,r,pin,call,20)
            finally:del model.generate,original
        else:
            d=decode.own(folder.parent,arm,r,pin,call,20)
        verify_saved(d,arm,r,pin,tok,20)
        assert d['inputs']=={k:r[k] for k in 'XG'}
        docs.append(d)
        print(name,len(docs),q,flush=True)
    result=audit(docs,control)
    atomic(folder/'qualification.json',dict(protocol='suffix-v7',checks=result,checkpoint=pin))
    return 0 if result['passed'] else 42

if __name__=='__main__':
    base,name,path,stage=sys.argv[1:]
    assert stage=='full'
    sys.exit(validate(Path(base),name,path))
