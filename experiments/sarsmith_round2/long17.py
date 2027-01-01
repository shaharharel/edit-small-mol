"""Validation-only sensitivity arm. Never alter the v5 query archive."""
from frozen_wave import *
from validation20 import reuse,build_arm,MODULES

def extended(x):
    cap=limits_for(x)
    if len(x)>256:
        cap.update(Y=4608,HSY=5120)
    return cap

def main(base,path):
    w=base.parent
    root=w/'frozen-17/input'
    rows=panel(queries(root,'qualification'))[:8]
    assert max(len(r['X']) for r in rows)==743
    tok=load_tokenizer(path)
    for name in ['F1','F4','F5','A3']:
        control,release=resolve(root,MATCH.get(name,name),'production')
        arm=FrozenArm(name,MATCH[name]) if name in MATCH else control
        folder=base/'long-v6'/name
        folder.mkdir(parents=True,exist_ok=True)
        gpu=torch.cuda.get_device_name()
        assert 'A100' in gpu
        if name=='F1':
            check_runtime(path,folder,release,False,gpu)
            model=load_backbone(path).eval()
            assert all('lora_' not in k and not v.requires_grad for k,v in model.named_parameters())
        if name in MATCH:
            pin=hashlib.sha256(json.dumps(release['weights'],sort_keys=True).encode()).hexdigest()
            old=w/'frozen-17/length-v5'/name
        else:
            import gc
            del call,model
            gc.collect()
            torch.cuda.empty_cache()
            src=w/'flex/A3/production/A3'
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
            old=base/'A3'
        call=decode.hf_call(model,tok,arm)
        docs=[]
        for r in rows:
            q=r['query_id']
            before=json.loads((old/(q+'.json')).read_text())
            decode.LIMITS.update(limits_for(r['X']))
            verify_saved(before,arm,r,pin,tok,20)
            decode.LIMITS.update(extended(r['X']))
            f=folder/(q+'.json')
            doc=json.loads(f.read_text()) if f.exists() else decode.own(folder.parent,arm,r,pin,reuse(before,call),20)
            verify_saved(doc,arm,r,pin,tok,20)
            for k,c in before['calls'].items():
                if doc['calls'][k]['ids'][:len(c['ids'])]!=c['ids']:raise ValueError((q,k,'changed prefix'))
            doc['decode']['limits']=dict(decode.LIMITS)
            docs.append(doc)
            print(name,q,len(docs),flush=True)
        result=audit(docs,control)
        atomic(folder/'extended.json',dict(checkpoint=pin,driver=digest(Path(__file__)),gpu=gpu,checks=result,hashes={r['query_id']:digest(folder/(r['query_id']+'.json')) for r in rows}))
        print(name,result,flush=True)
if __name__=='__main__':main(here,sys.argv[1])
