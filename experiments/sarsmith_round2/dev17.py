"""Publication-disjoint validation diagnostics only. Never read test data."""
from pathlib import Path
import sys,json,random,torch,pandas as pd,hashlib
import sarsmith_model
root=Path(__file__).resolve().parent
if (root/'round2.py').exists():sarsmith_model.__path__.insert(0,str(root))
from sarsmith_model.round2 import Arm,MODULES,SEED,epoch,encode,padded
from sarsmith_model.round2_training import Engine,Cache,digest,batches
from sarsmith_model.backbone import build_arm
from sarsmith_model.round2_decode import own,hf_call,LIMITS
from validation20 import panel,limits_for,queries,verify_saved

def log(event,**data):
    print(json.dumps(dict(event=event,**data),allow_nan=False),flush=True)

def main(path):
    arm=Arm("D2","B3")
    cache=Cache(root,"descriptor")
    random.seed(SEED)
    torch.manual_seed(SEED)
    out=root/'D2-v1'
    out.mkdir(exist_ok=True)
    train,val=[pd.read_parquet(root/'dataset'/(s+'.parquet')) for s in ['train','validation']]
    train=train[train.eligible].to_dict('records')
    valid=val[val.core].to_dict('records')
    assert len(valid)==1124
    assert all(digest(root/'dataset'/f)==h for h,f in (l.split() for l in (root/'dataset/SHA256SUMS').read_text().splitlines()) if f in ('train.parquet','validation.parquet'))
    order=epoch(train,arm,0)
    fixed=[(r,"HSY") for r,m in order if all(r[k] for k in "GHSY") and cache(r) is not None][:4]
    assert len(fixed)==4
    model,tok,_=build_arm(path,["shared"],32,64,0.05,MODULES,verbose=False)
    eng=Engine(model,tok,arm,120,cache)
    identity=dict(arm='D2',seed=SEED,files={p.name:digest(p) for p in root.glob('*.py')},data=digest(root/'dataset/SHA256SUMS'),cache=cache.ident)
    ck=out/'latest.pt'
    if ck.exists():eng.load(ck,identity)
    log('startup',step=eng.step,identity=identity)
    def sensitivity():
        model.eval()
        items=[next(z for z in encode(tok,r,arm,'Y') if z['prefix'] is not None) for r,_ in fixed[:2]]
        for mode in ('zero','shuffle','normal'):
            model.change.intervention=mode
            with torch.no_grad():
                scores=[float(l['Y'].mean()) for l,h in padded(model,arm,items)]
            log('probe',step=eng.step,mode=mode,nll=scores)
        eng.opt.zero_grad(set_to_none=True)
        padded(model,arm,items[:1])[0][0]['Y'].mean().backward()
        grads={name:float(torch.stack([p.grad.norm() for k,p in eng.params.items() if name in k and p.grad is not None]).norm()) for name in ['head.','change.','lora_']}
        assert all(g>0 for g in grads.values())
        log('product_only_grad',step=eng.step,**grads)
        eng.opt.zero_grad(set_to_none=True)
    if eng.step==0:sensitivity()
    for i,b in enumerate([fixed]*12+list(batches(order))[:100],1):
        if i<=eng.step:continue
        if i==1:log('initial',fixed=eng.evaluate([r for r,_ in fixed]),validation=eng.evaluate(valid[:16]))
        stats=eng.batch(b,True)
        log('update',**stats,exposure=[(r['pair_uid'],m) for r,m in b],peak=torch.cuda.max_memory_allocated())
        if i in (12,37,62,87,112):
            log('diagnostic',step=i,fixed=eng.evaluate([r for r,_ in fixed]),validation=eng.evaluate(valid[:16]))
            h=eng.save(ck,identity)
            eng.load(ck,identity)
            assert eng.step==i and digest(ck)==h
            log('restored',step=i,sha=h)
            if i in (12,112):sensitivity()
    call=hf_call(model,tok,arm)
    pin=digest(ck)
    for row in panel(queries(root,'qualification'))[:3]:
        LIMITS.update(limits_for(row['X']))
        before=model.change.calls
        doc=own(out,arm,row,pin,call,2)
        verify_saved(doc,arm,row,pin,tok,2)
        log('generated',query=row['query_id'],length=len(row['X']),injections=model.change.calls-before,attempts=doc['attempts'])

if __name__=='__main__':main(sys.argv[1])
