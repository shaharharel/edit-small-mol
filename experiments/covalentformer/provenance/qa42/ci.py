import json, numpy as np, pandas as pd
REPO='/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer'
P=pd.read_csv(f'{REPO}/data/steer_smoke2/steer_pairs.csv'); y=P.extent_delta.values.astype(float)
stack=np.load('/tmp/qa2/stack.npy'); d1=np.load('/tmp/qa2/pred_diam1.npy'); g=np.load('/tmp/qa2/g.npy')
def r2(a,p): return 1-((a-p)**2).sum()/((a-a.mean())**2).sum()
rng=np.random.default_rng(7); G=np.unique(g); B=4000
s=[];o=[];d=[]
for _ in range(B):
    gb=rng.choice(G,len(G),replace=True)
    idx=np.concatenate([np.where(g==k)[0] for k in gb])
    s.append(r2(y[idx],stack[idx])); o.append(r2(y[idx],d1[idx]))
    d.append(s[-1]-o[-1])
f=lambda v:(np.percentile(v,2.5),np.percentile(v,97.5))
print('CLUSTER BOOTSTRAP over %d scaffold components, B=%d'%(len(G),B))
print('  full 2D stack       R2 = %+.4f   95%% CI [%+.4f, %+.4f]'%(r2(y,stack),*f(s)))
print('  ONE INTEGER (diam)  R2 = %+.4f   95%% CI [%+.4f, %+.4f]'%(r2(y,d1),*f(o)))
print('  everything-over-one-integer = %+.4f  95%% CI [%+.4f, %+.4f]  (frac<=0: %.4f)'
      %(r2(y,stack)-r2(y,d1),*f(d),np.mean(np.array(d)<=0)))
print('\nSo a 4096-bit fingerprint + 52 descriptors + GBM buy %.4f R2 over ONE INTEGER.'%(r2(y,stack)-r2(y,d1)))
