"""(3) ENSEMBLE PHI FEASIBILITY. 50-conformer ensemble, MMFF to convergence, 3 master seeds."""
import sys, time, json, math
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.rdMolTransforms import GetDihedralDeg
from concurrent.futures import ProcessPoolExecutor
RDLogger.DisableLog('rdApp.*')

BASE='/Users/shaharharel/Documents/github/edit-small-mol/paper/reproducibility/metrics/planar_2d'
ACR = Chem.MolFromSmarts("[CH2]=[CH]C(=O)N")
NCONF=50; MAXIT=2000; RT=0.5924  # kcal/mol at 298K

def dev(d):
    d=abs(d); return min(d, abs(180.0-d))

def ens_one(args):
    smi, seed = args
    t0=time.time()
    mol=Chem.MolFromSmiles(smi)
    if mol is None: return None
    mm=mol.GetSubstructMatches(ACR)
    if not mm: return None
    b,a,c,_,n = [int(x) for x in mm[0]]
    mh=Chem.AddHs(mol)
    p=AllChem.ETKDGv3(); p.randomSeed=int(seed); p.pruneRmsThresh=-1.0
    cids=AllChem.EmbedMultipleConfs(mh, numConfs=NCONF, params=p)
    if len(cids)==0: return None
    res=AllChem.MMFFOptimizeMoleculeConfs(mh, maxIters=MAXIT, numThreads=1)
    devs=[]; ens=[]
    for cid,(rc,e) in zip(cids,res):
        if rc!=0:   # NOT converged / no params -> refuse, same rule as steer_params._embed
            continue
        d=dev(GetDihedralDeg(mh.GetConformer(cid), b,a,c,n))
        devs.append(d); ens.append(e)
    if not devs: return None
    devs=np.array(devs); ens=np.array(ens)
    emin=ens.min(); w=np.exp(-(ens-emin)/RT); w/=w.sum()
    return dict(smi=smi, seed=int(seed), n_conf_emb=len(cids), n_conv=len(devs),
                phi_min_dev=float(devs.min()),
                phi_lowE=float(devs[int(np.argmin(ens))]),
                phi_boltz=float((w*devs).sum()),
                phi_mean=float(devs.mean()),
                e_span=float(ens.max()-ens.min()),
                sec=time.time()-t0)

if __name__=='__main__':
    rng=np.random.RandomState(11)
    d=pd.read_csv(f'{BASE}/v2_cond.csv'); d=d[(d.smi.notna())&(d.acryl_match==True)]
    s1=[Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in d.smi.tolist()[:4000]]
    d2=pd.read_csv(f'{BASE}/covalentformer.csv'); d2=d2[(d2.smi.notna())&(d2.acryl_match==True)]
    s2=[Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in d2.smi.tolist()[:4000]]
    pool=sorted(set(s1))[:0]+[]
    u1=sorted(set(s1)); u2=sorted(set(s2))
    mols=[u1[i] for i in rng.choice(len(u1),30,replace=False)]+[u2[i] for i in rng.choice(len(u2),30,replace=False)]
    seeds=[42,1,2024]
    tasks=[(m,s) for s in seeds for m in mols]
    print('mols',len(mols),'tasks',len(tasks),flush=True)
    t0=time.time()
    with ProcessPoolExecutor(max_workers=12) as ex:
        out=list(ex.map(ens_one, tasks, chunksize=2))
    out=[o for o in out if o is not None]
    pd.DataFrame(out).to_csv('/tmp/qa2/ensemble_phi.csv',index=False)
    print('done rows',len(out),'wall %.1fs'%(time.time()-t0),flush=True)
