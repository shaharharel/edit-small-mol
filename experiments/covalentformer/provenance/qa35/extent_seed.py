"""Is `extent` itself an ETKDG seed lottery, the way phi is? Same molecules, 4 seeds."""
import sys, time, json
sys.path.insert(0,'/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer')
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from concurrent.futures import ProcessPoolExecutor
RDLogger.DisableLog('rdApp.*')

SEEDS=[20260915, 42, 1, 7]

def extent_seed(args):
    """Independent reimplementation of steer_params.fragment_extent with a settable seed."""
    smi, seed = args
    m=Chem.MolFromSmiles(smi)
    if m is None: return None
    mh=Chem.AddHs(Chem.Mol(m))
    p=AllChem.ETKDGv3(); p.randomSeed=int(seed)
    if AllChem.EmbedMolecule(mh,p)!=0: return None
    rc=AllChem.MMFFOptimizeMolecule(mh, maxIters=2000)
    if rc!=0: return None
    conf=mh.GetConformer()
    pos=np.array([list(conf.GetAtomPosition(a.GetIdx())) for a in mh.GetAtoms() if a.GetAtomicNum()>1])
    if len(pos)<2: return None
    dd=np.sqrt(((pos[:,None,:]-pos[None,:,:])**2).sum(-1))
    return float(dd.max())

if __name__=='__main__':
    d=pd.read_csv('/tmp/qa2/extent_pool.csv').dropna(subset=['extent'])
    rng=np.random.RandomState(3)
    sub=d.iloc[rng.choice(len(d), 1000, replace=False)].reset_index(drop=True)
    tasks=[(s,sd) for sd in SEEDS for s in sub.smi]
    t0=time.time()
    with ProcessPoolExecutor(max_workers=12) as ex:
        out=list(ex.map(extent_seed, tasks, chunksize=20))
    M=np.array(out, dtype=object).reshape(len(SEEDS), len(sub))
    df=pd.DataFrame(M.T, columns=['s%d'%s for s in SEEDS]); df['smi']=sub.smi.values
    df['repo_extent']=sub.extent.values
    df.to_csv('/tmp/qa2/extent_seeds.csv', index=False)
    print('wall %.1fs'%(time.time()-t0))
    A=df[['s%d'%s for s in SEEDS]].astype(float)
    ok=A.notna().all(axis=1)
    print('all-4-seeds defined: %d/%d'%(ok.sum(), len(df)))
    A=A[ok]
    # independent reimplementation vs the repo function at the SAME seed
    rep=df.repo_extent[ok].astype(float)
    print('reimpl(seed 20260915) vs steer_params.fragment_extent: max abs diff = %.2e, exact %.4f'
          %( (A['s20260915']-rep).abs().max(), float(((A['s20260915']-rep).abs()<1e-9).mean())))
    print('\nper-molecule across-seed sd: median %.3f  mean %.3f  p90 %.3f A'
          %(A.std(axis=1).median(), A.std(axis=1).mean(), A.std(axis=1).quantile(.9)))
    print('per-molecule across-seed RANGE: median %.3f  p90 %.3f  max %.3f A'
          %( (A.max(axis=1)-A.min(axis=1)).median(), (A.max(axis=1)-A.min(axis=1)).quantile(.9),
             (A.max(axis=1)-A.min(axis=1)).max()))
    print('\ncohort medians per seed:', {c: round(float(A[c].median()),4) for c in A.columns})
    print('cohort means  per seed:', {c: round(float(A[c].mean()),4) for c in A.columns})
    print('\npairwise correlation between seeds:')
    print(A.corr().round(4).to_string())
    # ICC-ish: between-molecule variance share
    within = (A.var(axis=1, ddof=1)).mean()
    between = A.mean(axis=1).var(ddof=1)
    print('\nbetween-molecule var %.4f, within-molecule(seed) var %.4f, ICC = %.4f'
          %(between, within, between/(between+within)))
