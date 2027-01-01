"""Independent validation-only replay. Verify the pinned final development checkpoint."""
import json,sys,torch,pandas as pd
from pathlib import Path
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
from dev17 import Arm,build_arm,Cache,digest,MODULES,encode,padded,log,Engine,hf_call,LIMITS,limits_for

@torch.inference_mode()
def run(name,path):
    assert name in ('D3','D4')
    out=root/(name+'-v1')
    ck=out/'latest.pt'
    state=torch.load(ck,map_location='cpu',weights_only=True)
    identity=state['identity']
    assert identity['arm']==name and state['step']==112
    assert all(digest(root/f)==h for f,h in identity['files'].items())
    assert digest(root/'dataset/SHA256SUMS')==identity['data']
    cache=Cache(root,'descriptor')
    assert cache.ident==identity['cache']
    df=pd.read_parquet(root/'dataset/validation.parquet')
    rows=df[df.core].sort_values(['paper_id','query','pair_uid']).to_dict('records')
    assert len(rows)==1124 and all(r['partition']=='validation' for r in rows)
    arm=Arm(name,'B3')
    model,tok,_=build_arm(path,['shared'],32,64,.05,MODULES,checkpointing=False,verbose=False)
    model.eval()
    eng=Engine(model,tok,arm,120,cache)
    assert set(eng.params)==set(state['params'])
    for k,p in eng.params.items():p.copy_(state['params'][k])
    del state
    log('verified',arm=name,checkpoint=digest(ck))
    if name=='D3':
        stats=eng.evaluate(rows)
        log('retrieval',**stats)
        return
    c=model.change
    lm=model.get_base_model()
    opener=tok.encode('<product>',add_special_tokens=False)
    def item(r):return next(encode(tok,r,arm,'Y'))
    def vector(prompt):
        ids=torch.tensor([tok.encode(prompt,add_special_tokens=False)+opener],device=model.device)
        return c.head(lm.model(input_ids=ids,use_cache=False).last_hidden_state[:,-1].float())
    for r in [rows[0],max(rows,key=lambda r:len(r['X']))]:
        z=item(r)
        end=z['prefix']
        ids=torch.tensor([z['ids'][:end+1]],device=model.device)
        assert ids[0,-len(opener):].tolist()==opener
        h,before=c.train_forward(lm,ids,torch.ones_like(ids),[dict(prefix=end,labels='-'*(end+1)+'Y')],[0])
        full=lm.lm_head(h[:,-1]).float()
        _,other=padded(model,arm,[item(dict(r,Y='CC'))])[0]
        calls=c.calls
        with c.generation(lm,opener):
            o=lm(input_ids=ids[:,:-len(opener)],use_cache=True,logits_to_keep=1)
            for j in range(-len(opener),0):
                o=lm(input_ids=ids[:,j,None],past_key_values=o.past_key_values,use_cache=True)
        assert c.calls==calls+1
        cached=o.logits[:,-1].float()
        log('causal',future_delta=float((c.head(before[0])-c.head(other)).abs().max()),
            tv=float((full.softmax(-1)-cached.softmax(-1)).abs().sum()/2),same_argmax=bool(full.argmax()==cached.argmax()))
    modes=('normal','zero','shuffled','disabled')
    docs=[json.loads(f.read_bytes()) for f in sorted((out/name).glob('*.json'))]
    call=hf_call(model,tok,arm)
    for i,doc in enumerate(docs):
        donor=next(x for x in docs[(i+1)%len(docs)]['calls'].values() if x['task']=='Y')
        v=vector(donor['prompt'])
        for t in doc['calls'].values():
            if t['task']!='Y':continue
            LIMITS.update(limits_for(doc['inputs']['X']))
            for mode in modes:
                c.override=v if mode=='shuffled' else None
                c.intervention='normal' if mode=='shuffled' else mode
                start=c.calls
                raw=call(doc['inputs'],'Y',t['context'],t['seed'])
                log('generation',mode=mode,seed=t['seed'],injected=c.calls>start,changed=t['ids']!=raw['ids'],raw=raw)
    c.override=None
    c.intervention='normal'
    # Paired teacher forcing. No reference product hidden state enters the conditioner.
    for i,r in enumerate(rows):
        other=rows[(i+len(rows)//2)%len(rows)]
        assert r['paper_id']!=other['paper_id']
        donor=vector(item(other)['prompt'])
        z=item(r)
        scores={}
        for mode in modes:
            c.intervention='normal' if mode=='shuffled' else mode
            c.override=donor if mode=='shuffled' else None
            scores[mode]=float(padded(model,arm,[z])[0][0]['Y'].mean())
        c.override=None
        log('nll',uid=r['pair_uid'],paper=r['paper_id'],query=r['query'],donor=other['pair_uid'],**scores)

if __name__=='__main__':run(sys.argv[2],sys.argv[3])
