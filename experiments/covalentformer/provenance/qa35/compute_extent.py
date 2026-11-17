"""Compute extent + size descriptors for a pooled cohort of real covalent molecules.
READ-ONLY on the repo; writes only to /tmp/qa2."""
import sys, os, time, json
sys.path.insert(0, '/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer')
import pandas as pd, numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
RDLogger.DisableLog('rdApp.*')
import steer_params as sp
from concurrent.futures import ProcessPoolExecutor

BASE = '/Users/shaharharel/Documents/github/edit-small-mol/paper/reproducibility/metrics/planar_2d'
# the five COVALENT generator cohorts (mol2mol_base is the non-covalent baseline, held out)
COV = ['covalentformer.csv','v1_covaFT.csv','v1_DAP.csv','v2_cond_DAP.csv','v2_cond.csv']

def load_pool(n_per=1200, seed=7):
    rng = np.random.RandomState(seed)
    rows = []
    for f in COV:
        d = pd.read_csv(os.path.join(BASE, f))
        d = d[d.smi.notna()]
        # real covalent molecules: acrylamide present
        if 'acryl_match' in d.columns:
            d = d[d.acryl_match == True]
        smis = d.smi.tolist()
        idx = rng.choice(len(smis), size=min(n_per, len(smis)), replace=False)
        for i in idx:
            rows.append((f.replace('.csv',''), smis[i]))
    # canonicalise + dedupe across the whole pool
    seen = {}
    for coh, s in rows:
        m = Chem.MolFromSmiles(s)
        if m is None: continue
        c = Chem.MolToSmiles(m)
        if c not in seen:
            seen[c] = coh
    return [(c, coh) for c, coh in seen.items()]

def one(args):
    can, coh = args
    m = Chem.MolFromSmiles(can)
    if m is None: return None
    ext = sp.fragment_extent(can)
    return dict(smi=can, cohort=coh, extent=ext,
                heavy=m.GetNumHeavyAtoms(),
                mw=float(Descriptors.MolWt(m)),
                rotb=int(Descriptors.NumRotatableBonds(m)),
                rings=int(Chem.rdMolDescriptors.CalcNumRings(m)),
                nbonds=int(m.GetNumBonds()))

if __name__ == '__main__':
    t0 = time.time()
    pool = load_pool()
    print('pool unique canonical molecules:', len(pool), flush=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        res = list(ex.map(one, pool, chunksize=25))
    res = [r for r in res if r is not None]
    df = pd.DataFrame(res)
    print('rows:', len(df), ' extent defined:', df.extent.notna().sum(),
          ' coverage %.4f' % (df.extent.notna().mean()), flush=True)
    df.to_csv('/tmp/qa2/extent_pool.csv', index=False)
    print('elapsed %.1fs' % (time.time()-t0), flush=True)
