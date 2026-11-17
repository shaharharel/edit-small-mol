"""(2) Descriptor null for `extent`: ECFP4 ridge, SCAFFOLD-DISJOINT outer AND inner splits."""
import numpy as np, pandas as pd, json
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog('rdApp.*')
d=pd.read_csv('/tmp/qa2/extent_pool.csv').dropna(subset=['extent']).reset_index(drop=True)
mols=[Chem.MolFromSmiles(s) for s in d.smi]
y=d.extent.values.astype(float)
hv=d.heavy.values.astype(float); mw=d.mw.values.astype(float)
scaf=[MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m else '' for m in mols]
print('unique Murcko scaffolds:', len(set(scaf)), 'of', len(d))
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
X=np.array([list(gen.GetFingerprintAsNumPy(m)) for m in mols], dtype=float)

def ridge_fit(Xtr,ytr,lam):
    Xb=np.c_[Xtr,np.ones(len(Xtr))]
    A=Xb.T@Xb + lam*np.eye(Xb.shape[1]); A[-1,-1]-=lam
    return np.linalg.solve(A, Xb.T@ytr)
def pred(Xte,b): return np.c_[Xte,np.ones(len(Xte))]@b
def R2(yt,yp): return 1-((yt-yp)**2).sum()/((yt-yt.mean())**2).sum()

def scaf_split(idx, scafs, frac, seed):
    r=np.random.RandomState(seed)
    us=sorted(set(scafs[i] for i in idx)); r.shuffle(us)
    k=int(len(us)*frac); hold=set(us[:k])
    te=[i for i in idx if scafs[i] in hold]; tr=[i for i in idx if scafs[i] not in hold]
    return np.array(tr), np.array(te)

scafs=np.array(scaf, dtype=object)
LAMS=[0.1,1,10,30,100,300,1000,3000,10000]
allidx=np.arange(len(d))
rows=[]
for seed in [0,1,2,3,4]:
    tr,te = scaf_split(allidx, scafs, 0.25, seed)
    # INNER split: ALSO scaffold-disjoint, carved out of train only
    itr,iva = scaf_split(tr, scafs, 0.25, 1000+seed)
    def run(feat, name):
        Xf = feat
        best=None
        for lam in LAMS:
            b=ridge_fit(Xf[itr],y[itr],lam); s=R2(y[iva],pred(Xf[iva],b))
            if best is None or s>best[1]: best=(lam,s)
        lam=best[0]
        b=ridge_fit(Xf[tr],y[tr],lam)
        return dict(feat=name, seed=seed, lam=lam, inner_R2=round(best[1],4),
                    outer_R2=round(R2(y[te],pred(Xf[te],b)),4), n_te=len(te))
    rows.append(run(X,'ECFP4(2048)'))
    rows.append(run(hv[:,None],'heavy'))
    rows.append(run(np.c_[hv,mw],'heavy+MolWt'))
    rows.append(run(np.c_[X,hv,mw],'ECFP4+heavy+MolWt'))
    # shuffled-y control on ECFP4
    ysh=y.copy(); np.random.RandomState(99+seed).shuffle(ysh)
    yy=y; y=ysh; rows.append(run(X,'ECFP4_SHUFFLED_y')); y=yy
R=pd.DataFrame(rows)
print('\nSCAFFOLD-DISJOINT outer, SCAFFOLD-DISJOINT inner (lambda chosen on inner):')
print(R.groupby('feat').outer_R2.agg(['mean','std','min','max']).round(4).to_string())
print('\nper-seed:'); print(R.pivot(index='seed',columns='feat',values='outer_R2').to_string())
print('\nchosen lambdas:'); print(R.pivot(index='seed',columns='feat',values='lam').to_string())
# ALSO: the WRONG way (random inner split) to size the self-deception, per the precedent
rows2=[]
for seed in [0,1,2,3,4]:
    tr,te=scaf_split(allidx,scafs,0.25,seed)
    r=np.random.RandomState(seed); perm=r.permutation(tr); k=int(len(tr)*0.25)
    iva,itr=perm[:k],perm[k:]
    best=None
    for lam in LAMS:
        b=ridge_fit(X[itr],y[itr],lam); s=R2(y[iva],pred(X[iva],b))
        if best is None or s>best[1]: best=(lam,s)
    b=ridge_fit(X[tr],y[tr],best[0]); rows2.append(dict(seed=seed,lam=best[0],outer_R2=R2(y[te],pred(X[te],b))))
print('\nECFP4 with a RANDOM inner split (the known-bad protocol): mean outer R2 = %.4f, lambdas %s'
      %(np.mean([r['outer_R2'] for r in rows2]), [r['lam'] for r in rows2]))
R.to_json('/tmp/qa2/descriptor_null.json',orient='records',indent=1)
