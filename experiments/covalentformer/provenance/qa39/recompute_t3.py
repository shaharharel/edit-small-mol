import sys, json, numpy as np, pandas as pd, itertools
sys.path.insert(0,'/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer/provenance/qa37')
from feats import desc, scaffold, ecfp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, KFold
import warnings; warnings.filterwarnings('ignore')
REPO='/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer'
LAM=[1e-3,1e-2,1e-1,1,3,10,30,100,300,1000,3000,1e4,3e4,1e5]
def r2(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()

def load(ds):
    P=pd.read_csv(f'{REPO}/data/{ds}/steer_pairs.csv')
    y=P.extent_delta.values.astype(float)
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
    E=np.array([F(r.variant)-F(r.parent) for r in P.itertuples()],np.float32)
    # scaffold-component groups (union-find over parent & variant Murcko scaffolds)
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
    gid={}; g_scaf=np.array([gid.setdefault(find(S(r.parent)),len(gid)) for r in P.itertuples()])
    # parent-identity groups
    pid={}; g_par=np.array([pid.setdefault(r.parent,len(pid)) for r in P.itertuples()])
    di=keys.index('diam')
    return P,y,X[:,[di]],E,g_scaf,g_par,len(gid),len(pid)

def run(Xm,y,g,outer='group',inner='matched',seed=0,nfold=5):
    rng=np.random.default_rng(seed)
    pred=np.zeros(len(y)); lams=[]
    splitter = GroupKFold(n_splits=nfold).split(Xm,y,g) if outer=='group' else \
               KFold(n_splits=nfold,shuffle=True,random_state=seed).split(Xm)
    for tr,te in splitter:
        gi=g[tr]; nin=min(4,len(np.unique(gi)))
        best=(LAM[0],-9e9)
        for lam in LAM:
            ip=np.zeros(len(tr))
            isp = GroupKFold(n_splits=nin).split(Xm[tr],y[tr],gi) if inner=='matched' else \
                  KFold(n_splits=4,shuffle=True,random_state=seed).split(Xm[tr])
            for a,b in isp:
                s_=StandardScaler().fit(Xm[tr][a])
                ip[b]=Ridge(alpha=lam).fit(s_.transform(Xm[tr][a]),y[tr][a]).predict(s_.transform(Xm[tr][b]))
            sc_=r2(y[tr],ip)
            if sc_>best[1]: best=(lam,sc_)
        lam=best[0]; lams.append(lam)
        s_=StandardScaler().fit(Xm[tr])
        pred[te]=Ridge(alpha=lam).fit(s_.transform(Xm[tr]),y[tr]).predict(s_.transform(Xm[te]))
    return r2(y,pred), lams

OUT={}
for ds in ['steer_smoke2','steer_smoke3']:
    P,y,Xd,E,g_scaf,g_par,ncomp,npar=load(ds)
    print(f'\n########## {ds}: n={len(P)} parents={npar} scaffold-components={ncomp}  y sd={y.std():.4f}',flush=True)
    OUT[ds]={'n':len(P),'n_parents':npar,'n_scaffold_components':ncomp,'y_sd':float(y.std())}
    for split_name,g in [('scaffold_disjoint',g_scaf),('parent_disjoint',g_par)]:
        for inner in ['matched','random']:
            a,la=run(Xd,y,g,'group',inner); b,lb=run(E,y,g,'group',inner)
            key=f'{split_name}/inner_{inner}'
            OUT[ds][key]={'one_integer_diam':a,'ecfp4':b,'ecfp4_minus_1int':b-a,
                          'lam_1int':la,'lam_ecfp':lb}
            print(f'  {key:34s} 1int={a:+.4f}  ECFP4={b:+.4f}  ECFP4-1int={b-a:+.4f}  '
                  f'{"ECFP4 WINS" if b>a else "INTEGER WINS"}',flush=True)
    # random (non-disjoint) outer, for reference
    a,_=run(Xd,y,g_scaf,'random','matched'); b,_=run(E,y,g_scaf,'random','matched')
    OUT[ds]['random_outer/inner_random']={'one_integer_diam':a,'ecfp4':b,'ecfp4_minus_1int':b-a}
    print(f'  {"random_outer (NOT disjoint)":34s} 1int={a:+.4f}  ECFP4={b:+.4f}  ECFP4-1int={b-a:+.4f}  '
          f'{"ECFP4 WINS" if b>a else "INTEGER WINS"}',flush=True)
json.dump(OUT,open('/tmp/qa39res/t3_recompute.json','w'),indent=1,default=float)
print('\nwritten /tmp/qa39res/t3_recompute.json')
