"""Does ensemble-averaging rescue the CReM d_extent label? 30 conformers, 2 master seeds."""
import json,sys,numpy as np,time
RP='/Users/shaharharel/Documents/github/edit-small-mol'
from rdkit import Chem, RDLogger; from rdkit.Chem import AllChem
RDLogger.DisableLog('rdApp.*')
from concurrent.futures import ProcessPoolExecutor
NC=30
def ens(a):
    smi,seed=a; t0=time.time()
    m=Chem.MolFromSmiles(smi)
    mh=Chem.AddHs(m); p=AllChem.ETKDGv3(); p.randomSeed=int(seed); p.pruneRmsThresh=-1.0
    cids=AllChem.EmbedMultipleConfs(mh,numConfs=NC,params=p)
    res=AllChem.MMFFOptimizeMoleculeConfs(mh,maxIters=2000,numThreads=1)
    vs=[]
    for cid,(rc,e) in zip(cids,res):
        if rc!=0: continue
        c=mh.GetConformer(cid)
        P=np.array([list(c.GetAtomPosition(x.GetIdx())) for x in mh.GetAtoms() if x.GetAtomicNum()>1])
        vs.append(float(np.sqrt(((P[:,None]-P[None])**2).sum(-1)).max()))
    if not vs: return None
    return (float(np.mean(vs)), float(np.max(vs)), len(vs), time.time()-t0)
if __name__=='__main__':
    rows=json.load(open(RP+'/experiments/covalentformer/results/stage0_crem_probe.json'))['rows'][:100]
    smis=sorted(set([r['parent'] for r in rows]+[r['variant'] for r in rows]))
    SE=[101,202]
    tasks=[(s,sd) for sd in SE for s in smis]
    t0=time.time()
    with ProcessPoolExecutor(max_workers=12) as ex: out=list(ex.map(ens,tasks,chunksize=2))
    print('%d molecules x %d seeds x %d conf, wall %.0fs, %.2f s/mol single-core'
          %(len(smis),len(SE),NC,time.time()-t0,np.mean([o[3] for o in out if o])))
    V=[[out[k*len(smis)+i] for i in range(len(smis))] for k in range(len(SE))]
    for label,ix in [('ensemble MEAN extent',0),('ensemble MAX extent',1)]:
        M={sd:{smis[i]:(V[k][i][ix] if V[k][i] else None) for i in range(len(smis))} for k,sd in enumerate(SE)}
        good=[r for r in rows if all(M[sd][r['parent']] is not None and M[sd][r['variant']] is not None for sd in SE)]
        D=np.array([[M[sd][r['variant']]-M[sd][r['parent']] for sd in SE] for r in good])
        noise=D.var(axis=1,ddof=1).mean(); true=D.mean(1).var(ddof=1)-noise/2
        print('\n%s  (n=%d pairs)'%(label,len(good)))
        print('  corr(signed d) between master seeds = %+.3f | SIGN AGREEMENT %.3f'
              %(np.corrcoef(D[:,0],D[:,1])[0,1], float((np.sign(D[:,0])==np.sign(D[:,1])).mean())))
        print('  var: observed %.3f  seed-noise %.3f  true %.3f  => RELIABILITY %.3f'
              %(D[:,0].var(ddof=1),noise,true,true/(true+noise)))
        print('  median |d| = %.3f A'%np.median(np.abs(D[:,0])))
