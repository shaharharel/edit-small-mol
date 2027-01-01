"""CPU fixed random nonlinear feature diagnostic against the same parent ridge fit.
No test access or generator parameter changes. Use the existing cached targets.
"""
from pathlib import Path
import numpy as np, pandas as pd, torch
from sarsmith_model.round2_training import Cache
from sarsmith_model.round2 import alignment

def effective(z):
    g=np.linalg.eigvalsh(np.cov(z.astype(float),rowvar=False))
    g=g[g>1e-10]
    if not len(g):return 0.
    p=g/g.sum()
    return np.exp(-p@np.log(p))

def run(root):
    t,v=[pd.read_parquet(root/'dataset'/f'{s}.parquet') for s in ['train','validation']]
    t=t[t.eligible];v=v[v.core & v.eligible]
    assert not set(t.paper_id)&set(v.paper_id) and (len(t),len(v))==(78652,938)
    n=len(t); data=pd.concat([t,v])
    out=[];dims=[]
    for kind in ['descriptor','graph']:
        c=Cache(root,kind)
        x=data.canonX.map(c.lookup).to_numpy()
        y=data.canonY.map(c.lookup).to_numpy()
        assert np.isfinite(x).all() and np.isfinite(y).all()
        proj=np.random.default_rng(42).normal(size=(c.dim,96)).astype('float32') / np.sqrt(96.)
        z=np.vstack([c.a[i]@proj if kind=='graph' else c.a[i] for i in np.array_split(x,100)])
        z=((z-z[:n].mean(0))/np.maximum(z[:n].std(0),1e-5)).astype('float32')
        def target(s):return ((c.a[y[s]]-c.a[x[s]]-c.mu)/c.sd).astype('float32')
        f=z@np.random.default_rng(21).normal(size=(z.shape[1],192)).astype('float32')/np.sqrt(z.shape[1])
        f=np.maximum(f,0)
        f=((f-f[:n].mean(0))/np.maximum(f[:n].std(0),1e-5)).astype('float32')
        for label,a in [('linear',z),('plus_relu',np.c_[z,f])]:
            rhs=np.zeros((a.shape[1],c.dim))
            for i in range(0,n,1024):
                s=slice(i,min(n,i+1024));rhs+=a[s].T@target(s)
            w=np.linalg.solve(a[:n].T@a[:n]+100*np.eye(a.shape[1]),rhs)
            for part,s in [('train',slice(n)),('validation',slice(n,None))]:
                count=0;ss=np.zeros(c.dim);sy=ss.copy();sq=ss.copy();loss=0
                for i in np.array_split(np.arange(len(x))[s],80 if part=='train' else 1):
                    p=a[i]@w;y0=target(i)
                    ss+=((y0-p)**2).sum(0);sy+=y0.astype(float).sum(0);sq+=(y0.astype(float)**2).sum(0)
                    loss+=len(i)*alignment(torch.tensor(p).float(),torch.tensor(y0),kind).item()
                    count+=len(i)
                var=sq-sy**2/count
                row=dict(encoder=kind,model=label,split=part,n=count,R2=1-ss.sum()/var.sum(),loss=loss/count)
                if part=='validation':
                    row.update(pred_var=p.var(0).mean(),target_var=y0.var(0).mean(),effective_pred=effective(p),effective_target=effective(y0))
                if kind=='descriptor':
                    import json
                    for k,key in enumerate(json.loads((root/kind/'key.json').read_text())['dimensions']):
                        dims.append(dict(model=label,split=part,name=key,R2=1-ss[k]/var[k] if var[k]>1e-8 else None))
                print(row,flush=True);out.append(row)
            pd.DataFrame(out).to_csv(root/'wave1/capacity.csv',index=False)
            pd.DataFrame(dims).to_csv(root/'wave1/capacity_descriptor.csv',index=False)
if __name__=='__main__':run(Path.home()/'Documents/SARsmith/round2')
