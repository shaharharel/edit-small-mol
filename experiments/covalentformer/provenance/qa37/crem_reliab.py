"""Direct test: recompute extent on the 295 CReM pairs under 4 ETKDG seeds. How reproducible is d_extent?"""
import json,sys,numpy as np
RP='/Users/shaharharel/Documents/github/edit-small-mol'
from rdkit import Chem, RDLogger; from rdkit.Chem import AllChem
RDLogger.DisableLog('rdApp.*')
from concurrent.futures import ProcessPoolExecutor
SEEDS=[20260915,42,1,7]
def E(a):
    smi,seed=a
    m=Chem.MolFromSmiles(smi)
    if m is None: return None
    mh=Chem.AddHs(m); p=AllChem.ETKDGv3(); p.randomSeed=int(seed)
    if AllChem.EmbedMolecule(mh,p)!=0: return None
    if AllChem.MMFFOptimizeMolecule(mh,maxIters=2000)!=0: return None
    c=mh.GetConformer()
    P=np.array([list(c.GetAtomPosition(a_.GetIdx())) for a_ in mh.GetAtoms() if a_.GetAtomicNum()>1])
    return float(np.sqrt(((P[:,None]-P[None])**2).sum(-1)).max())
if __name__=='__main__':
    rows=json.load(open(RP+'/experiments/covalentformer/results/stage0_crem_probe.json'))['rows']
    smis=sorted(set([r['parent'] for r in rows]+[r['variant'] for r in rows]))
    tasks=[(s,sd) for sd in SEEDS for s in smis]
    with ProcessPoolExecutor(max_workers=12) as ex: out=list(ex.map(E,tasks,chunksize=5))
    V=np.array(out,dtype=object).reshape(len(SEEDS),len(smis))
    M={s:{smis[i]:V[k,i] for i in range(len(smis))} for k,s in enumerate(SEEDS)}
    good=[r for r in rows if all(M[s][r['parent']] is not None and M[s][r['variant']] is not None for s in SEEDS)]
    print('CReM pairs defined under all 4 seeds: %d/%d'%(len(good),len(rows)))
    D=np.array([[M[s][r['variant']]-M[s][r['parent']] for s in SEEDS] for r in good])  # SIGNED delta
    A=np.abs(D)
    print('\nsigned d_extent, pairwise SEED-vs-SEED agreement across the 295 CReM pairs:')
    for i in range(4):
        for j in range(i+1,4):
            print('  seed %-9s vs %-9s: corr(signed) %+.3f  corr(|d|) %+.3f  SIGN AGREEMENT %.3f'
                  %(SEEDS[i],SEEDS[j],np.corrcoef(D[:,i],D[:,j])[0,1],np.corrcoef(A[:,i],A[:,j])[0,1],
                    float((np.sign(D[:,i])==np.sign(D[:,j])).mean())))
    noise=D.var(axis=1,ddof=1).mean(); tot=D[:,0].var(ddof=1); true=D.mean(1).var(ddof=1)-noise/4
    print('\nVARIANCE of the CReM pair d_extent label (A^2):')
    print('  observed (1 seed) %.3f | seed-noise %.3f (%.0f%%) | true %.3f (%.0f%%)'
          %(tot,noise,100*noise/tot,true,100*true/tot))
    print('  => RELIABILITY of a single-seed CReM d_extent label = %.3f'%(true/(true+noise)))
    print('  median |d_extent| per seed:', [round(float(np.median(A[:,k])),3) for k in range(4)])
    print('  per-PAIR across-seed sd of d_extent: median %.3f A'%np.median(D.std(axis=1,ddof=1)))
