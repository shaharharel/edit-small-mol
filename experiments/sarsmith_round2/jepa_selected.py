"""Replay only the selected B checkpoint. This program has no optimizer or generation."""
import json,sys,torch,numpy as np,pandas as pd
from pathlib import Path
from sarsmith_model.round2 import heads,encode,padded,MODULES,alignment
from sarsmith_model.round2_training import Cache,digest
from jepa_gradients import probe
from experiments.sarsmith_round2.train import resolve,verify
from experiments.sarsmith_round2.runtime import check_runtime
from sarsmith_model.backbone import build_arm

def select(root):
    v=pd.read_parquet(root/'dataset/validation.parquet')
    t=pd.read_parquet(root/'dataset/train.parquet')
    val=v[v.core&v.eligible]
    sample=t[t.core&t.eligible].sample(8,random_state=17)
    assert set(val.partition)=={'validation'} and len(val)==938 and set(sample.partition)=={'train'}
    return val.to_dict('records'),sample.to_dict('records')

def prepare(root,stage):
    stage.mkdir(exist_ok=True)
    v,t=select(root)
    for kind in ('descriptor','graph'):
        c=Cache(root,kind)
        torch.save(dict(ident=c.ident,targets={r['pair_uid']:c(r) for r in v+t}),stage/(kind+'.pt'))

def run(stage,name,modelpath):
    assert name in ('B1','B2','B3','B4')
    root=Path('../input');verify(root,training=True)
    arm,release=resolve(root,name,'production')
    ck=stage/'best.pt'
    meta=json.loads((stage/'complete.json').read_text())
    assert digest(ck)==meta['checkpoint']
    st=torch.load(ck,map_location='cpu',weights_only=True)
    assert st['identity']==meta['identity'] and st['identity']['release']==release and st['identity']['arm']==vars(arm)
    check_runtime(modelpath,stage,release,False,torch.cuda.get_device_name())
    val,train=select(root)
    saved=torch.load(stage/(arm.encoder+'.pt'),weights_only=True,map_location='cpu')
    assert saved['ident']==release['encoders'][arm.encoder]
    def target(r):return saved['targets'][r['pair_uid']]
    model,tok,_=build_arm(modelpath,['shared'],arm.rank,arm.rank*2,.05,MODULES,checkpointing=False,verbose=False)
    model.eval()
    head=heads(model.config.hidden_size,len(target(val[0]))).to(model.device).eval()
    params={k:p for k,p in model.named_parameters() if 'lora_' in k}
    params.update({'head.'+k:p for k,p in head.named_parameters()})
    assert set(params)==set(st['params'])
    with torch.no_grad():
        for k,p in params.items():p.copy_(st['params'][k])
        del st
        preds=[]
        for r in val:
            z=next(z for z in encode(tok,r,arm,'HSY') if z['prefix'] is not None)
            _,h=padded(model,arm,[z])[0]
            preds.append(head(h).cpu())
        p=torch.stack(preds);y=torch.stack([target(r) for r in val])
        assert torch.isfinite(p).all()
        mse=((p-y)**2).mean(0)
        var=y.var(0,unbiased=False)
        report=dict(arm=name,step=meta['step'],checkpoint=meta['checkpoint'],rows=len(p),loss=alignment(p,y,arm.encoder).item(),baseline=alignment(torch.zeros_like(y),y,arm.encoder).item(),cosine=torch.nn.functional.cosine_similarity(p,y).mean().item(),pred_norm=p.norm(dim=1).mean().item(),actual_norm=y.norm(dim=1).mean().item(),pred_variance=p.var(0,unbiased=False).mean().item(),target_variance=var.mean().item(),R2=1-(mse.sum()/var.sum()).item(),R2_dimensions=[1-(a/b).item() if b>1e-8 else None for a,b in zip(mse,var)])
        np.savez_compressed(stage/'alignment.npz',ids=[r['pair_uid'] for r in val],prediction=p.numpy(),target=y.numpy())
    report['gradients']=probe(model,tok,arm,head,target,train)
    tmp=stage/'report.tmp';tmp.write_text(json.dumps(report,allow_nan=False));tmp.replace(stage/'report.json')

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare(Path(sys.argv[2]),Path(sys.argv[3]))
    else:run(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
