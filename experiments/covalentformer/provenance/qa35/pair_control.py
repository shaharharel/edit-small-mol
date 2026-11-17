"""(1) THE CONTROL: does MW+Tanimoto matching change |d_extent| vs unmatched random pairs?"""
import numpy as np, pandas as pd, json
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')

d = pd.read_csv('/tmp/qa2/extent_pool.csv').dropna(subset=['extent']).reset_index(drop=True)
N = len(d); print('N molecules', N, flush=True)
ext = d.extent.values; mw = d.mw.values; hv = d.heavy.values.astype(float)

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in d.smi]
S = np.zeros((N,N), dtype=np.float32)
for i in range(N):
    S[i] = np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps), dtype=np.float32)
dMW = np.abs(mw[:,None]-mw[None,:]).astype(np.float32)
dE  = np.abs(ext[:,None]-ext[None,:]).astype(np.float32)
iu = np.triu_indices(N,1)
S_=S[iu]; dMW_=dMW[iu]; dE_=dE[iu]
I_=iu[0]; J_=iu[1]
print('total unordered pairs', len(S_), flush=True)

masks = {
 'A_MWmatched_TC0.4-0.6': (dMW_<=5.0)&(S_>=0.4)&(S_<=0.6),
 'C_MWmatched_only':      (dMW_<=5.0),
 'D_TC0.4-0.6_only':      (S_>=0.4)&(S_<=0.6),
}
masks['B_random_all'] = np.ones(len(S_), dtype=bool)
masks['E_random_excl_A'] = ~masks['A_MWmatched_TC0.4-0.6']

rng = np.random.RandomState(2026)
SAMP = 200000
samples = {}
for k,m in masks.items():
    idx = np.flatnonzero(m)
    print(k, 'available pairs', len(idx), flush=True)
    if len(idx)>SAMP: idx = rng.choice(idx, SAMP, replace=False)
    samples[k] = idx

def stats(idx):
    v = dE_[idx]
    return dict(n=int(len(v)), median=float(np.median(v)), mean=float(v.mean()),
                q25=float(np.percentile(v,25)), q75=float(np.percentile(v,75)),
                q90=float(np.percentile(v,90)),
                frac_gt0_5=float((v>0.5).mean()), frac_gt1=float((v>1.0).mean()),
                frac_gt2=float((v>2.0).mean()), frac_gt3=float((v>3.0).mean()),
                mean_dMW=float(dMW_[idx].mean()), mean_TC=float(S_[idx].mean()))

out = {k: stats(v) for k,v in samples.items()}
for k,v in out.items():
    print('%-24s n=%7d  median|dE|=%.3f  mean=%.3f  IQR[%.3f,%.3f]  >1A %.1f%%  >2A %.1f%%  <dMW>=%.1f <TC>=%.3f'
          % (k, v['n'], v['median'], v['mean'], v['q25'], v['q75'], 100*v['frac_gt1'], 100*v['frac_gt2'],
             v['mean_dMW'], v['mean_TC']), flush=True)

# molecule-level CLUSTER bootstrap on median(A) - median(B/E)
def cluster_boot(idxA, idxB, B=2000, seed=5):
    r = np.random.RandomState(seed)
    iA, jA, vA = I_[idxA], J_[idxA], dE_[idxA]
    iB, jB, vB = I_[idxB], J_[idxB], dE_[idxB]
    diffs=[]
    for b in range(B):
        keep = r.rand(N) < 0.5           # random half of molecules (cluster resample w/o replacement is unstable for pairs)
        mA = keep[iA]&keep[jA]; mB = keep[iB]&keep[jB]
        if mA.sum()<50 or mB.sum()<50: continue
        diffs.append(np.median(vA[mA]) - np.median(vB[mB]))
    diffs=np.array(diffs)
    return float(diffs.mean()), float(np.percentile(diffs,2.5)), float(np.percentile(diffs,97.5))

for ref in ['B_random_all','E_random_excl_A']:
    m,lo,hi = cluster_boot(samples['A_MWmatched_TC0.4-0.6'], samples[ref])
    print('BOOTSTRAP median(A) - median(%s) = %+.4f A  95%%CI [%+.4f, %+.4f]'%(ref,m,lo,hi), flush=True)
    out['boot_A_minus_'+ref]=dict(mean=m, lo=lo, hi=hi)

# same control expressed the way phi's was: a fixed threshold
json.dump(out, open('/tmp/qa2/pair_control.json','w'), indent=1)

# ---- (2) IS EXTENT JUST SIZE? --------------------------------------------------
from numpy.linalg import lstsq
def r2(y, yhat): return 1 - ((y-yhat)**2).sum()/((y-y.mean())**2).sum()
res={}
for name, X in [('heavy', hv[:,None]), ('MolWt', mw[:,None]),
                ('heavy+MolWt', np.c_[hv,mw]),
                ('heavy+rotb+rings', np.c_[hv, d.rotb.values, d.rings.values]),
                ('nbonds', d.nbonds.values[:,None].astype(float))]:
    Xa=np.c_[X, np.ones(N)]
    beta,_,_,_ = lstsq(Xa, ext, rcond=None)
    res[name]=float(r2(ext, Xa@beta))
    print('extent ~ %-20s in-sample R2 = %.4f'%(name,res[name]), flush=True)
# residual after removing size (heavy+MolWt)
Xa=np.c_[hv,mw,np.ones(N)]; beta,_,_,_=lstsq(Xa,ext,rcond=None)
resid = ext - Xa@beta
np.save('/tmp/qa2/resid.npy', resid); json.dump(res, open('/tmp/qa2/size_r2.json','w'), indent=1)
dR = np.abs(resid[:,None]-resid[None,:]).astype(np.float32)[iu]
print('\nRESIDUAL (extent minus size fit) |d_resid|:', flush=True)
for k,idx in samples.items():
    v=dR[idx]
    print('  %-24s median=%.3f mean=%.3f  >1A %.1f%%'%(k,np.median(v),v.mean(),100*(v>1).mean()), flush=True)
print('sd(extent)=%.3f  sd(resid)=%.3f'%(ext.std(), resid.std()), flush=True)
np.save('/tmp/qa2/dE_sample.npy', np.array([0]))
