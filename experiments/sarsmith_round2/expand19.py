"""Independent validation sensitivity study. No changes to v5/v6 archives."""
from frozen_wave import *
from validation20 import build_arm, MODULES
from transformers import LogitsProcessorList

class SuffixPenalty:
    """Soft penalty for repeated motif runs. Generated tokens only, no stop overrides."""
    def __init__(self,prompt_length):
        self.start=prompt_length
        self.counts={}

    def __call__(self,input_ids,scores):
        assert input_ids.size(0)==1
        tokens=input_ids[0,self.start:]
        if len(tokens)<25:return scores
        tail=tokens[-25:].tolist()
        key=tuple(tail[:-1])
        row=self.counts.setdefault(key,{})
        row[tail[-1]]=row.get(tail[-1],0)+1
        for token,count in self.counts.get(tuple(tail[1:]),{}).items():
            if count>=3:scores[0,token]-=min(8.,2.*(count-2))
        return scores

def wrap(model):
    original=model.generate
    def generate(**kwargs):
        assert 'logits_processor' not in kwargs
        proc=SuffixPenalty(kwargs['input_ids'].size(1))
        return original(logits_processor=LogitsProcessorList([proc]),**kwargs)
    model.generate=generate
    return original

def main(base,path):
    w=base.parent
    root=w/'frozen-17/input'
    rows=panel(queries(root,'qualification'))[:16]
    assert max(len(r['X']) for r in rows)==743
    tok=load_tokenizer(path)
    for name in ['F1','A3','F4','F5']:
        control,release=resolve(root,MATCH.get(name,name),'production')
        arm=FrozenArm(name,MATCH[name]) if name in MATCH else control
        folder=base/'suffix-v7'/name
        folder.mkdir(parents=True,exist_ok=True)
        gpu=torch.cuda.get_device_name()
        assert 'A100' in gpu
        if name in ('F1','F4'):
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
        pilot=base/'suffix-v7'/name
        receipt=json.loads((pilot/'study.json').read_text())
        assert receipt['checks']['passed'] and receipt['checkpoint']==pin
        folder=base/'expanded-v7'/name
        folder.mkdir(parents=True,exist_ok=True)
        for r in rows:
            q=r['query_id']

            decode.LIMITS.update(limits_for(r['X']))

            # All long inputs receive the same intervention, irrespective of old results.
            # Identical short inputs use complete token-verified archives.
            long=len(r['X'])>256
            f=folder/(q+'.json')
            if r in rows[:8]:
                prior=pilot/f.name
                assert digest(prior)==receipt['hashes'][q]
                doc=json.loads(prior.read_text())
                if not f.exists():atomic(f,doc)
                assert json.loads(f.read_text())==doc
            elif long:
                original=wrap(model)
                try:doc=decode.own(folder.parent,arm,r,pin,call,20)
                finally:
                    del model.generate,original
            else:
                doc=decode.own(folder.parent,arm,r,pin,call,20)
            verify_saved(doc,arm,r,pin,tok,20)
            docs.append(doc)
            print(name,q,len(docs),flush=True)
        result=audit(docs,control)
        atomic(folder/'study.json',dict(protocol='suffix-v7',eligibility='len(X)>256',production=False,checkpoint=pin,driver=digest(Path(__file__)),gpu=gpu,checks=result,hashes={r['query_id']:digest(folder/(r['query_id']+'.json')) for r in rows}))
        print(name,result,flush=True)
        if name=='A3':
            del model,call,params,state,p
            gc.collect()
            torch.cuda.empty_cache()
if __name__=='__main__':main(here,sys.argv[1])
