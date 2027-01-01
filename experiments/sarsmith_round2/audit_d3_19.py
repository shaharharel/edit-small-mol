"""Audit blinded validation positives, training bank and parent control without LM calls."""
from wave_watch import BASE
from sarsmith_model.round2_training import Cache
from sarsmith_model.jepa_contrast19 import Bank,contrast,signature
import numpy as np,pandas as pd,torch,json
root=BASE.parent
cache=Cache(root,'descriptor')
train=pd.read_parquet(root/'dataset/train.parquet')
valid=pd.read_parquet(root/'dataset/validation.parquet')
train=train[train.eligible].to_dict('records')
valid=valid[valid.core].to_dict('records')
assert not {r['paper_id'] for r in train}&{r['paper_id'] for r in valid}
bank=Bank(train,cache)
x=np.asarray([cache.a[cache.lookup[r[0][0]]] for r in bank.bank],dtype='float64')
y=np.stack([r[-1].numpy() for r in bank.bank]).astype(float)
x=(x-x.mean(0))/x.std(0,ddof=1).clip(1e-6)
coef=np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@(y-y.mean(0)))
np.testing.assert_allclose(coef,bank.ridge.numpy(),atol=1e-5)
results=[]
for r in valid:
    t=cache(r)
    if t is None:continue
    delta=cache.a[cache.lookup[r['canonY']]]-cache.a[cache.lookup[r['canonX']]]
    np.testing.assert_allclose(t.numpy()*cache.sd+cache.mu,delta,atol=1e-4,rtol=1e-5)
    v,n=bank.candidates(r,t,0)
    assert n==1 and torch.equal(t,v[0]) and len(set(map(signature,v)))==129
    assert torch.equal(v,bank.candidates(r,t,33)[0])
    pred=torch.linspace(-1,1,len(t),requires_grad=True)
    loss,s=contrast(pred,v,n)
    raw=v.numpy().astype(float)
    normalized=raw/np.maximum(1e-12,np.linalg.norm(raw,axis=1,keepdims=True))
    a=pred.detach().numpy().astype(float)
    scores=normalized@(a/np.linalg.norm(a))
    np.testing.assert_allclose(s.detach().numpy(),scores,atol=2e-6)
    np.testing.assert_allclose(loss.item(),np.log(np.exp(10*scores).sum())-10*scores[0],atol=2e-5)
    parent=(np.asarray(cache.a[cache.lookup[r['canonX']]],float)-bank.mu.numpy())/bank.sd.numpy()@coef+y.mean(0)
    ranks=[]
    for p in (parent,y.mean(0),t.numpy()):
        z=normalized@p
        ranks.append(1+sum(z[1:]>=z[0]))
    results.append(ranks)
print('training bank',len(y),'aligned validation',len(results),'parent/mean/oracle')
print([np.mean(np.asarray(results)<=k,axis=0).tolist() for k in (1,5,10)])
