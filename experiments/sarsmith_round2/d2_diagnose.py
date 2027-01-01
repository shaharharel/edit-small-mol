"""Validation only. Replay the development checkpoint, compare residual interventions."""
import sys,torch,json,pandas as pd
from pathlib import Path
import sarsmith_model
if (Path(__file__).parent/"change_condition.py").exists():
    sarsmith_model.__path__.insert(0,str(Path(__file__).parent))
from sarsmith_model.backbone import build_arm
from sarsmith_model.round2 import Arm,encode,MODULES,padded
from sarsmith_model.round2_training import digest
from sarsmith_model.change_condition import restore_change
from sarsmith_model.round2_decode import hf_call,LIMITS
from validation20 import limits_for

@torch.inference_mode()
def main(root,modelpath):
    ck=root/'D2-v1/latest.pt'
    pin=digest(ck)
    assert pin=='027f01ade65a88970ee209da1a8fe4aea494f3726f382757fd76642cae09a490'
    state=torch.load(ck,weights_only=True,map_location='cpu')
    assert state['step']==112 and digest(root/'dataset/SHA256SUMS')==state['identity']['data']
    h=next(l.split()[0] for l in (root/'dataset/SHA256SUMS').read_text().splitlines() if l.split()[1]=='validation.parquet')
    assert digest(root/'dataset/validation.parquet')==h
    df=pd.read_parquet(root/'dataset/validation.parquet')
    df=df[df.core].sort_values(['paper_id','query','pair_uid'])
    assert len(df)==1124 and df['query'].nunique()==308 and set(df.partition)=={'validation'}
    model,tok,_=build_arm(modelpath,['shared'],32,64,.05,MODULES,checkpointing=False,verbose=False)
    model.eval()
    params={k:p for k,p in model.named_parameters() if 'lora_' in k}
    assert set(params)=={k for k in state['params'] if 'lora_' in k}
    for k,p in params.items():p.copy_(state['params'][k])
    restore_change(model,state['params'])
    del state
    arm=Arm('D2','B3')
    lm=model.get_base_model()
    c=model.change
    opener=tok.encode('<product>',add_special_tokens=False)
    def item(r):return next(encode(tok,r,arm,'Y'))
    def emit(**kw):print(json.dumps(kw,allow_nan=False),flush=True)
    rows=df.to_dict('records')
    for r in [rows[0],max(rows,key=lambda r:len(r['X']))]:
        z=item(r)
        ids=torch.tensor([z['ids'][:z['prefix']+1]],device=model.device)
        assert ids[0,-len(opener):].tolist()==opener
        emb,h0=c.inject(lm,ids,ids.new_tensor([0]),ids.new_tensor([ids.size(1)-1]))
        full=lm(inputs_embeds=emb,use_cache=False,logits_to_keep=1).logits[0,-1].float()
        start=c.calls
        with c.generation(lm,opener):
            o=lm(input_ids=ids[:,:-len(opener)],use_cache=True,logits_to_keep=1)
            for j in range(-len(opener),0):
                o=lm(input_ids=ids[:,j,None],past_key_values=o.past_key_values,use_cache=True)
        assert c.calls==start+1
        cached=o.logits[0,-1].float()
        _,h1=padded(model,arm,[item(dict(r,Y='CC'))])[0]
        emit(event='causal',length=len(r['X']),future_delta=float((c.head(h0[0])-c.head(h1)).abs().max()),
             max_logit_diff=float((full-cached).abs().max()),same_argmax=bool(full.argmax()==cached.argmax()),
             tv=float((full.softmax(0)-cached.softmax(0)).abs().sum()/2))
    # Rotate predictions between different publications. Score one row at a time to preserve padding.
    by_query={}
    for r in rows:
        z=item(r)
        pos=z['prefix']
        prefix=torch.tensor([z['ids'][:pos+1]],device=model.device)
        vec=c.head(lm.model(input_ids=prefix,use_cache=False).last_hidden_state[0,-1].float())
        by_query[r['pair_uid']]=vec
    call=hf_call(model,tok,arm)
    for i,r in enumerate(rows):
        donor=rows[(i+len(rows)//2)%len(rows)]
        assert donor['paper_id']!=r['paper_id']
        z=item(r)
        scores={}
        for mode in ('normal','zero','shuffled'):
            c.intervention='zero' if mode=='zero' else 'normal'
            handle=None
            if mode=='shuffled':
                handle=c.head.register_forward_hook(lambda m,inp,out:by_query[donor['pair_uid']].expand_as(out))
            try:
                output,_=padded(model,arm,[z])[0]
                scores[mode]=float(output['Y'].mean())
            finally:
                if handle:handle.remove()
        emit(event='nll',query=r['query'],paper=r['paper_id'],uid=r['pair_uid'],donor=donor['pair_uid'],**scores)
    c.intervention='normal'
    # Replay autonomous contexts under changed predictions only. No official attempts are replaced.
    for p in sorted((root/'D2-v1/D2').glob('*.json')):
        doc=json.loads(p.read_bytes())
        for t in doc['calls'].values():
            if t['task']!='Y':continue
            LIMITS.update(limits_for(doc['inputs']['X']))
            for mode in ('zero','shuffled'):
                c.intervention='zero' if mode=='zero' else 'normal'
                handle=None
                if mode=='shuffled':
                    # Validation-only diagnostic donor from a separate model-generated context.
                    other=next(json.loads(q.read_bytes()) for q in sorted(p.parent.glob('*.json')) if q!=p)
                    donor=next(x for x in other['calls'].values() if x['task']=='Y')
                    ids=torch.tensor([tok.encode(donor['prompt'],add_special_tokens=False)+opener],device=model.device)
                    value=c.head(lm.model(input_ids=ids,use_cache=False).last_hidden_state[:,-1].float())
                    handle=c.head.register_forward_hook(lambda m,inp,out:value.expand_as(out))
                try:
                    prior=c.calls
                    raw=call(doc['inputs'],'Y',t['context'],t['seed'])
                    emit(event='generation',mode=mode,changed=raw['ids']!=t['ids'],injected=c.calls>prior,seed=t['seed'],query=p.stem,raw=raw)
                finally:
                    if handle:handle.remove()
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
