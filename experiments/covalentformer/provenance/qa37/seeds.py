import sys, os, json, pandas as pd
from concurrent.futures import ProcessPoolExecutor
REPO='/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer'
sys.path.insert(0,REPO)

def work(a):
    smi, seed = a
    import steer_params as SP
    try:
        return smi, seed, SP.fragment_extent(smi, master_seed=seed)
    except Exception:
        return smi, seed, None

if __name__=='__main__':
    P=pd.read_csv(f'{REPO}/data/steer_smoke2/steer_pairs.csv')
    mols=sorted(set(P.parent)|set(P.variant))
    SEEDS=[777, 424242]
    jobs=[(s,sd) for sd in SEEDS for s in mols]
    print('mols',len(mols),'jobs',len(jobs), flush=True)
    out={}
    done=0
    with ProcessPoolExecutor(max_workers=8) as ex:
        for smi,sd,v in ex.map(work, jobs, chunksize=4):
            out.setdefault(smi,{})[str(sd)]=v
            done+=1
            if done%100==0: print('done',done,flush=True)
    rows=[dict(smi=k, **{f's{sd}':v.get(str(sd)) for sd in SEEDS}) for k,v in out.items()]
    pd.DataFrame(rows).to_csv('/tmp/qa2/extent_multiseed.csv',index=False)
    print('WROTE', len(rows), flush=True)
