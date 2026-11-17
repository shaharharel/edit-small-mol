import sys, json, numpy as np, pandas as pd
sys.path.insert(0,'/tmp/qa2')
from feats import desc, scaffold, ecfp, geom_proxy
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from scipy.optimize import nnls
import warnings; warnings.filterwarnings('ignore')
REPO='/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer'
rng=np.random.default_rng(0)
P=pd.read_csv(f'{REPO}/data/steer_smoke2/steer_pairs.csv'); y=P.extent_delta.values.astype(float)
c1={}; c2={}
def D(s):
    if s not in c1: c1[s]={**desc(s), **geom_proxy(s)}
    return c1[s]
keys=sorted(D(P.parent.iloc[0]))
X=np.nan_to_num(np.array([[D(r.variant)[k]-D(r.parent)[k] for k in keys] for r in P.itertuples()],float))
def F(s):
    if s not in c2: c2[s]=ecfp(s)
    return c2[s]
E=np.array([F(r.variant)-F(r.parent) for r in P.itertuples()],np.float32)
sc={};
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
print('n=%d  feats=%d  scaffold-components=%d'%(len(P),X.shape[1],len(gid)))
LAM=[1e-2,1e-1,1,3,10,30,100,300,1000,3000,1e4,3e4]

def fit_ridge(Xtr,ytr,Xte,lam):
    s=StandardScaler().fit(Xtr); return Ridge(alpha=lam).fit(s.transform(Xtr),ytr).predict(s.transform(Xte))
def fit_gbm(Xtr,ytr,Xte,**kw):
    return HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05,max_depth=4,min_samples_leaf=20,
            l2_regularization=1.0,random_state=0,**kw).fit(Xtr,ytr).predict(Xte)

MODELS={'ridge_desc': lambda a,b,c,l: fit_ridge(a,b,c,l),
        'ridge_ecfp': None,'ridge_both':None,'gbm_desc':None}
def r2(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()

def build(Xtr_d,Xtr_e,ytr,Xte_d,Xte_e,lam_d,lam_e,lam_b):
    return {'ridge_desc':fit_ridge(Xtr_d,ytr,Xte_d,lam_d),
            'ridge_ecfp':fit_ridge(Xtr_e,ytr,Xte_e,lam_e),
            'ridge_both':fit_ridge(np.hstack([Xtr_d,Xtr_e]),ytr,np.hstack([Xte_d,Xte_e]),lam_b),
            'gbm_desc':fit_gbm(Xtr_d,ytr,Xte_d)}
NAMES=['ridge_desc','ridge_ecfp','ridge_both','gbm_desc']

def outer(Xd,Xe,y,g,label,shuffle=False):
    yy=rng.permutation(y) if shuffle else y
    oof={n:np.zeros(len(y)) for n in NAMES}; stack=np.zeros(len(y)); W=[]
    for tr,te in GroupKFold(n_splits=5).split(Xd,yy,g):
        gi=g[tr]; nin=min(4,len(np.unique(gi)))
        # inner grouped CV: pick lambda per feature block AND learn stack weights -- all on TRAIN only
        inner={n:np.zeros(len(tr)) for n in NAMES}
        lams={}
        for blk,Xb in (('d',Xd[tr]),('e',Xe[tr]),('b',np.hstack([Xd[tr],Xe[tr]]))):
            best=(LAM[0],-9e9)
            for lam in LAM:
                ip=np.zeros(len(tr))
                for a,b in GroupKFold(n_splits=nin).split(Xb,yy[tr],gi): ip[b]=fit_ridge(Xb[a],yy[tr][a],Xb[b],lam)
                s=r2(yy[tr],ip)
                if s>best[1]: best=(lam,s)
            lams[blk]=best[0]
        for a,b in GroupKFold(n_splits=nin).split(Xd[tr],yy[tr],gi):
            pr=build(Xd[tr][a],Xe[tr][a],yy[tr][a],Xd[tr][b],Xe[tr][b],lams['d'],lams['e'],lams['b'])
            for n in NAMES: inner[n][b]=pr[n]
        A=np.column_stack([inner[n] for n in NAMES]); w,_=nnls(A,yy[tr]); W.append(w)
        pr=build(Xd[tr],Xe[tr],yy[tr],Xd[te],Xe[te],lams['d'],lams['e'],lams['b'])
        for n in NAMES: oof[n][te]=pr[n]
        stack[te]=np.column_stack([pr[n] for n in NAMES])@w
    print(f'--- {label} ---')
    for n in NAMES: print(f'  {n:14s} R2={r2(yy,oof[n]):+.4f}')
    print(f'  {"STACK(nested)":14s} R2={r2(yy,stack):+.4f}   mean weights '+
          ' '.join(f'{n}={np.mean([w[i] for w in W]):.2f}' for i,n in enumerate(NAMES)))
    return oof, stack, r2(yy,stack)

di=[keys.index(k) for k in ['diam']]
o1,_,_=outer(X[:,di],np.zeros((len(y),1)),y,g,'ONE INTEGER (delta topological diameter) only')
oof,stack,r2s=outer(X,E,y,g,'FULL conformer-free feature set (%d desc + 4096 ECFP4)'%X.shape[1])
_,_,r2sh=outer(X,E,y,g,'SHUFFLED-y control',shuffle=True)
np.save('/tmp/qa2/stack.npy',stack); np.save('/tmp/qa2/oof_ridge_desc.npy',oof['ridge_desc'])
np.save('/tmp/qa2/pred_diam1.npy',o1['ridge_desc']); np.save('/tmp/qa2/g.npy',g)
np.save('/tmp/qa2/Xfull.npy',X); json.dump(keys,open('/tmp/qa2/keys2.json','w'))
json.dump(dict(one_integer=r2(y,o1['ridge_desc']), stack=r2s, shuffled=r2sh,
               **{k:r2(y,v) for k,v in oof.items()}), open('/tmp/qa2/res_v2.json','w'), indent=1)
