"""Decompose var(extent) into: 2D-topology / conformer-seed-noise / real conformational signal."""
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog('rdApp.*')
df=pd.read_csv('/tmp/qa2/extent_seeds.csv'); cols=['s20260915','s42','s1','s7']
A=df[cols].astype(float); ok=A.notna().all(axis=1); df=df[ok].reset_index(drop=True); A=A[ok].reset_index(drop=True)
mols=[Chem.MolFromSmiles(s) for s in df.smi]
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
X=np.array([list(gen.GetFingerprintAsNumPy(m)) for m in mols],float)
hv=np.array([m.GetNumHeavyAtoms() for m in mols],float)
scafs=np.array([MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols],dtype=object)
def ridge(Xtr,ytr,lam):
    Xb=np.c_[Xtr,np.ones(len(Xtr))]; M=Xb.T@Xb+lam*np.eye(Xb.shape[1]); M[-1,-1]-=lam
    return np.linalg.solve(M,Xb.T@ytr)
def P(Xt,b): return np.c_[Xt,np.ones(len(Xt))]@b
def R2(a,p): return 1-((a-p)**2).sum()/((a-a.mean())**2).sum()
def ssplit(idx,frac,seed):
    r=np.random.RandomState(seed); us=sorted(set(scafs[i] for i in idx)); r.shuffle(us)
    h=set(us[:int(len(us)*frac)])
    return (np.array([i for i in idx if scafs[i] not in h]), np.array([i for i in idx if scafs[i] in h]))
allidx=np.arange(len(df)); LAMS=[1,10,30,100,300,1000]
targets={'single seed (20260915)':A['s20260915'].values,'mean of 4 seeds (de-noised)':A[cols].values.mean(1)}
for tn,y in targets.items():
    outs=[]
    for s in range(5):
        tr,te=ssplit(allidx,0.25,s); itr,iva=ssplit(tr,0.25,1000+s)
        best=max(((l,R2(y[iva],P(X[iva],ridge(X[itr],y[itr],l)))) for l in LAMS),key=lambda t:t[1])
        outs.append(R2(y[te],P(X[te],ridge(X[tr],y[tr],best[0]))))
    print('ECFP4 -> %-28s scaffold-disjoint R2 = %.4f (sd %.4f)  [var(y)=%.3f]'%(tn,np.mean(outs),np.std(outs),y.var(ddof=1)))
noise=A[cols].var(axis=1,ddof=1).mean()
yt=A[cols].values.mean(1); vtot_true=yt.var(ddof=1)-noise/4
print('\nVARIANCE BUDGET for a single-seed `extent` label (A^2):')
print('  total observed var                : %.3f'%A['s20260915'].var(ddof=1))
print('  conformer-seed noise var          : %.3f  (%.0f%%)'%(noise,100*noise/A['s20260915'].var(ddof=1)))
print('  true between-molecule var         : %.3f  (%.0f%%)'%(vtot_true,100*vtot_true/A['s20260915'].var(ddof=1)))
