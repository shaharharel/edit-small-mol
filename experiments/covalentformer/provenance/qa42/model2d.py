import sys, json, numpy as np, pandas as pd
sys.path.insert(0,'/tmp/qa2')
from feats import desc, scaffold, ecfp
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
REPO='/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer'
rng=np.random.default_rng(0)

P=pd.read_csv(f'{REPO}/data/steer_smoke2/steer_pairs.csv')
y=P.extent_delta.values.astype(float)
print('n pairs',len(P),'y mean %.4f sd %.4f'%(y.mean(),y.std()))

# --- features: DELTA of every descriptor (variant - parent)
cache={}
def D(s):
    if s not in cache: cache[s]=desc(s)
    return cache[s]
keys=sorted(D(P.parent.iloc[0]).keys())
X=np.array([[D(r.variant)[k]-D(r.parent)[k] for k in keys] for r in P.itertuples()],dtype=float)
X=np.nan_to_num(X)
print('desc delta dims',X.shape)

# --- ECFP4 delta (count of bit presence difference) 4096
fc={}
def F(s):
    if s not in fc: fc[s]=ecfp(s)
    return fc[s]
E=np.array([F(r.variant)-F(r.parent) for r in P.itertuples()],dtype=np.float32)
print('ecfp delta dims',E.shape)

# --- SCAFFOLD-DISJOINT groups (union-find over parent & variant Murcko scaffolds)
sc={}
def S(s):
    if s not in sc: sc[s]=scaffold(s)
    return sc[s]
par={}
def find(a):
    while par.setdefault(a,a)!=a: par[a]=par[par[a]]; a=par[a]
    return a
def uni(a,b):
    ra,rb=find(a),find(b)
    if ra!=rb: par[ra]=rb
for r in P.itertuples(): uni(S(r.parent), S(r.variant))
groups=np.array([find(S(r.parent)) for r in P.itertuples()])
gid={g:i for i,g in enumerate(sorted(set(groups)))}
g=np.array([gid[x] for x in groups])
print('scaffold components:',len(gid),'largest %d'%pd.Series(g).value_counts().iloc[0])

LAM=[1e-3,1e-2,1e-1,1,3,10,30,100,300,1000,3000,1e4,3e4,1e5]
NF=5

def oof_ridge(Xm, y, g, name, nfold=NF, shuffle_y=False):
    yy = rng.permutation(y) if shuffle_y else y
    pred=np.zeros(len(yy)); lams=[]
    for tr,te in GroupKFold(n_splits=nfold).split(Xm,yy,g):
        # INNER lambda selection with MATCHED (group-disjoint) inner split  -- per finding #182
        best=(None,-9e9)
        ginner=g[tr]
        nin=min(4,len(np.unique(ginner)))
        for lam in LAM:
            ip=np.zeros(len(tr))
            for itr,ite in GroupKFold(n_splits=nin).split(Xm[tr],yy[tr],ginner):
                sc_=StandardScaler().fit(Xm[tr][itr])
                m=Ridge(alpha=lam).fit(sc_.transform(Xm[tr][itr]),yy[tr][itr])
                ip[ite]=m.predict(sc_.transform(Xm[tr][ite]))
            r2=1-((yy[tr]-ip)**2).sum()/((yy[tr]-yy[tr].mean())**2).sum()
            if r2>best[1]: best=(lam,r2)
        lam=best[0]; lams.append(lam)
        sc_=StandardScaler().fit(Xm[tr])
        m=Ridge(alpha=lam).fit(sc_.transform(Xm[tr]),yy[tr])
        pred[te]=m.predict(sc_.transform(Xm[te]))
    r2=1-((yy-pred)**2).sum()/((yy-yy.mean())**2).sum()
    print(f'{name:42s} R2={r2:+.4f}   lambdas={lams}')
    return r2, pred

def oof_gbm(Xm,y,g,name,nfold=NF):
    pred=np.zeros(len(y))
    for tr,te in GroupKFold(n_splits=nfold).split(Xm,y,g):
        m=HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05,max_depth=4,
                                        min_samples_leaf=20,l2_regularization=1.0,random_state=0).fit(Xm[tr],y[tr])
        pred[te]=m.predict(Xm[te])
    r2=1-((y-pred)**2).sum()/((y-y.mean())**2).sum()
    print(f'{name:42s} R2={r2:+.4f}')
    return r2,pred

res={}
di=keys.index('diam')
res['diam_1int'],p_diam = oof_ridge(X[:,[di]],y,g,'(a) ONE INTEGER: delta topological diameter')
res['diam_shuf'],_ = oof_ridge(X[:,[di]],y,g,'    shuffled-y control (1 int)',shuffle_y=True)
res['ecfp4'],p_ecfp = oof_ridge(E,y,g,'(b) ECFP4 delta (4096 bits)')
res['ecfp4_shuf'],_ = oof_ridge(E,y,g,'    shuffled-y control (ECFP4)',shuffle_y=True)
res['desc_all'],p_desc = oof_ridge(X,y,g,f'(c) ALL {X.shape[1]} 2D descriptor deltas (ridge)')
res['desc_gbm'],p_gbm = oof_gbm(X,y,g,f'(d) ALL {X.shape[1]} 2D descriptor deltas (GBM)')
XE=np.hstack([X,E])
res['ecfp_desc'],p_both = oof_ridge(XE,y,g,'(e) ECFP4 + all descriptors (ridge)')
res['desc_shuf'],_ = oof_ridge(X,y,g,'    shuffled-y control (descriptors)',shuffle_y=True)

# blend GBM(desc) + ridge(ECFP+desc) -- simple average, no tuning on test
p_blend=0.5*(p_gbm+p_both)
r2b=1-((y-p_blend)**2).sum()/((y-y.mean())**2).sum()
print(f'{"(f) BLEND 0.5*GBM(desc)+0.5*ridge(ecfp+desc)":42s} R2={r2b:+.4f}')
res['blend']=r2b

# best predictor = argmax
cands={'desc_all':p_desc,'desc_gbm':p_gbm,'ecfp_desc':p_both,'blend':p_blend,'ecfp4':p_ecfp}
best=max(cands,key=lambda k:1-((y-cands[k])**2).sum()/((y-y.mean())**2).sum())
print('BEST 2D model:',best, res.get(best,r2b))
np.save('/tmp/qa2/pred_best.npy',cands[best])
np.save('/tmp/qa2/pred_diam.npy',p_diam)
np.save('/tmp/qa2/groups.npy',g)
np.save('/tmp/qa2/X.npy',X); json.dump(keys,open('/tmp/qa2/keys.json','w'))
json.dump({k:float(v) for k,v in res.items()}|{'best':best},open('/tmp/qa2/res2d.json','w'),indent=1)
