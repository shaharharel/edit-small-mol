"""How much of a matched-pair d_extent is real, and how much is the conformer seed?"""
import numpy as np, pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, Descriptors
RDLogger.DisableLog('rdApp.*')
df=pd.read_csv('/tmp/qa2/extent_seeds.csv')
cols=['s20260915','s42','s1','s7']
A=df[cols].astype(float); ok=A.notna().all(axis=1); df=df[ok].reset_index(drop=True); A=A[ok].reset_index(drop=True)
N=len(df); print('N',N)
mols=[Chem.MolFromSmiles(s) for s in df.smi]
mw=np.array([Descriptors.MolWt(m) for m in mols]); hv=np.array([m.GetNumHeavyAtoms() for m in mols],float)
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
fps=[gen.GetFingerprint(m) for m in mols]
S=np.array([DataStructs.BulkTanimotoSimilarity(f,fps) for f in fps])
dMW=np.abs(mw[:,None]-mw[None,:]); iu=np.triu_indices(N,1)
mask=(dMW[iu]<=5.0)&(S[iu]>=0.4)&(S[iu]<=0.6)
I,J=iu[0][mask],iu[1][mask]
print('matched pairs inside the 1000-mol seed panel:',len(I))
V=A.values
for a in range(4):
    for b in range(a+1,4):
        da=np.abs(V[I,a]-V[J,a]); db=np.abs(V[I,b]-V[J,b])
        sd=(V[I,a]-V[J,a]); sdb=(V[I,b]-V[J,b])
        print('  seeds %-10s vs %-10s : corr(|dE|)=%.3f  corr(signed dE)=%.3f  sign-agreement=%.3f  median|dE| %.3f/%.3f'
              %(cols[a],cols[b],np.corrcoef(da,db)[0,1],np.corrcoef(sd,sdb)[0,1],
                float((np.sign(sd)==np.sign(sdb)).mean()), np.median(da), np.median(db)))
# variance decomposition on the SIGNED pair delta
true_mol = V.mean(axis=1)                  # 4-seed mean ~ de-noised per-molecule extent
noise_var = V.var(axis=1, ddof=1).mean()
d_true = true_mol[I]-true_mol[J]
var_dtrue_corrected = d_true.var(ddof=1) - 2*noise_var/4     # mean-of-4 still carries noise/4
d_obs = V[I,0]-V[J,0]
print('\nSIGNED matched-pair delta: var(observed, 1 seed)=%.3f  var(true, noise-corrected)=%.3f  var(seed noise)=%.3f'
      %(d_obs.var(ddof=1), var_dtrue_corrected, 2*noise_var))
rel = var_dtrue_corrected/(var_dtrue_corrected+2*noise_var)
print('=> RELIABILITY of a single-seed matched-pair extent label = %.3f  (%.0f%% of its variance is the conformer seed)'
      %(rel, 100*(1-rel)))
# same for RANDOM pairs
rI,rJ=np.triu_indices(N,1); r=np.random.RandomState(1); sel=r.choice(len(rI),len(I),replace=False)
rI,rJ=rI[sel],rJ[sel]
dt=(true_mol[rI]-true_mol[rJ]); vt=dt.var(ddof=1)-2*noise_var/4
print('RANDOM pairs: var(true)=%.3f  reliability=%.3f'%(vt, vt/(vt+2*noise_var)))
# per-molecule reliability
bet=true_mol.var(ddof=1)-noise_var/4
print('per-MOLECULE extent: var(true)=%.3f var(noise)=%.3f reliability(1 seed)=%.3f'%(bet,noise_var,bet/(bet+noise_var)))
