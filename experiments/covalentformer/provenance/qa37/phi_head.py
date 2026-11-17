"""Headroom + ensemble-size dependence of min-over-ensemble phi."""
import numpy as np, pandas as pd, time
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.rdMolTransforms import GetDihedralDeg
from concurrent.futures import ProcessPoolExecutor
RDLogger.DisableLog('rdApp.*')
d=pd.read_csv('/tmp/qa2/ensemble_phi.csv')
P=d.pivot_table(index='smi',columns='seed',values='phi_min_dev').dropna()
v=P.mean(axis=1).values
print('phi_min_dev (mean of 3 seeds) distribution over %d molecules:'%len(v))
for q in [10,25,50,75,90,95,99]: print('  p%-3d = %.3f deg'%(q,np.percentile(v,q)))
print('  max = %.3f   frac<1deg %.3f  frac<2deg %.3f  frac<5deg %.3f  frac>20deg %.3f'
      %(v.max(),(v<1).mean(),(v<2).mean(),(v<5).mean(),(v>20).mean()))
print('  sd = %.3f'%v.std(ddof=1))
ACR=Chem.MolFromSmarts("[CH2]=[CH]C(=O)N")
def dev(x): x=abs(x); return min(x,abs(180.-x))
def run(smi):
    m=Chem.MolFromSmiles(smi); mm=m.GetSubstructMatches(ACR)
    b,a,c,_,n=[int(x) for x in mm[0]]
    mh=Chem.AddHs(m); p=AllChem.ETKDGv3(); p.randomSeed=777; p.pruneRmsThresh=-1.0
    cids=AllChem.EmbedMultipleConfs(mh,numConfs=200,params=p)
    res=AllChem.MMFFOptimizeMoleculeConfs(mh,maxIters=2000,numThreads=1)
    ds=[dev(GetDihedralDeg(mh.GetConformer(c_),b,a,c,n)) for c_,(rc,e) in zip(cids,res) if rc==0]
    ds=np.array(ds)
    return [float(ds[:k].min()) if len(ds)>=k else np.nan for k in (10,25,50,100,200)]
if __name__=='__main__':
    sm=list(P.index)[:30]
    t0=time.time()
    with ProcessPoolExecutor(max_workers=10) as ex: out=list(ex.map(run,sm))
    M=np.array(out)
    print('\nENSEMBLE-SIZE DEPENDENCE of min-over-ensemble phi (same ensemble, growing N), n=%d mols, wall %.0fs:'%(len(M),time.time()-t0))
    for i,k in enumerate([10,25,50,100,200]):
        print('  N=%3d : median %.3f  mean %.3f  p90 %.3f deg'%(k,np.nanmedian(M[:,i]),np.nanmean(M[:,i]),np.nanpercentile(M[:,i],90)))
