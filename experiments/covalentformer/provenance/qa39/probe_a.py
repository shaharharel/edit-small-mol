"""Can ANY defensible-looking construction produce (a) 1int=0.3993, ECFP4=0.4048 (ECFP4 wins)?
Tests the #181 error (lambda chosen by max over the HELD-OUT fold) and some feature variants."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0,'/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer/provenance/qa37')
from feats import desc, scaffold, ecfp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
import warnings; warnings.filterwarnings('ignore')
REPO='/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer'
LAM=[1e-3,1e-2,1e-1,1,3,10,30,100,300,1000,3000,1e4,3e4,1e5]
def r2(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
P=pd.read_csv(f'{REPO}/data/steer_smoke2/steer_pairs.csv'); y=P.extent_delta.values.astype(float)
c={}
def D(s):
    if s not in c: c[s]=desc(s)
    return c[s]
keys=sorted(D(P.parent.iloc[0]))
X=np.nan_to_num(np.array([[D(r.variant)[k]-D(r.parent)[k] for k in keys] for r in P.itertuples()],float))
fc={}
def F(s):
    if s not in fc: fc[s]=ecfp(s)
    return fc[s]
Ed=np.array([F(r.variant)-F(r.parent) for r in P.itertuples()],np.float32)   # delta
Ev=np.array([F(r.variant)            for r in P.itertuples()],np.float32)   # variant only
Ex=np.array([np.abs(F(r.variant)-F(r.parent)) for r in P.itertuples()],np.float32)  # symmetric diff
sc={}
def S(s):
    if s not in sc: sc[s]=scaffold(s)
    return sc[s]
par={}
def find(a):
    while par.setdefault(a,a)!=a: par[a]=par[par[a]]; a=par[a]
    return a
for r in P.itertuples():
    ra,rb=find(S(r.parent)),find(S(r.variant))
    if ra!=rb: par[ra]=rb
gid={}; g=np.array([gid.setdefault(find(S(r.parent)),len(gid)) for r in P.itertuples()])
di=keys.index('diam'); Xd=X[:,[di]]

def oof_testlam(Xm,y,g,nfold=5):
    """#181 ERROR: pick lambda by max R2 ON THE HELD-OUT FOLD."""
    pred=np.zeros(len(y))
    for tr,te in GroupKFold(n_splits=nfold).split(Xm,y,g):
        best=(None,-9e9)
        s_=StandardScaler().fit(Xm[tr])
        for lam in LAM:
            p=Ridge(alpha=lam).fit(s_.transform(Xm[tr]),y[tr]).predict(s_.transform(Xm[te]))
            sc2=r2(y[te],p) if len(te)>1 else -9e9
            if sc2>best[1]: best=(lam,sc2); bp=p
        pred[te]=bp
    return r2(y,pred)
def oof_fixed(Xm,y,g,lam,nfold=5):
    pred=np.zeros(len(y))
    for tr,te in GroupKFold(n_splits=nfold).split(Xm,y,g):
        s_=StandardScaler().fit(Xm[tr])
        pred[te]=Ridge(alpha=lam).fit(s_.transform(Xm[tr]),y[tr]).predict(s_.transform(Xm[te]))
    return r2(y,pred)

print('TARGET (a): 1int=0.3993  ECFP4=0.4048  (ECFP4 wins by +0.0055)\n')
print('--- #181 error: lambda selected ON THE HELD-OUT FOLD (scaffold-disjoint outer) ---')
a=oof_testlam(Xd,y,g); b=oof_testlam(Ed,y,g)
print(f'  1int={a:+.4f}  ECFP4_delta={b:+.4f}  diff={b-a:+.4f}  {"ECFP4 WINS" if b>a else "INTEGER WINS"}')
print('\n--- ECFP4 feature variants (matched inner-split lambda via fixed sweep, best honest) ---')
for nm,M in [('ECFP4 delta',Ed),('ECFP4 variant-only',Ev),('ECFP4 |delta| (symm)',Ex)]:
    vals={lam:oof_fixed(M,y,g,lam) for lam in [1,10,30,100,300,1000]}
    bl=max(vals,key=vals.get)
    print(f'  {nm:22s} best-over-fixed-lam R2={vals[bl]:+.4f} (lam={bl:g})   [this is itself optimistic]')
print('\n--- one-integer variants ---')
for nm,k in [('diam',  'diam'),('nbonds','nbonds'),('heavy','heavy'),('radius','radius')]:
    v=X[:,[keys.index(k)]]
    vals={lam:oof_fixed(v,y,g,lam) for lam in [1e-2,1e-1,1,10,100]}
    print(f'  delta {nm:10s} best-over-fixed-lam R2={max(vals.values()):+.4f}')
