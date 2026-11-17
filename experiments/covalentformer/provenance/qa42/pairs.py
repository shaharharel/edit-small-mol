import pandas as pd, numpy as np, glob, os
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
P='/Users/shaharharel/Documents/github/edit-small-mol/paper/reproducibility/metrics/planar_2d/'
SEED=8675309                      # my own seed, not the lead's
rng=np.random.default_rng(SEED)

frames=[]
for f in sorted(glob.glob(P+'*.csv')):
    c=os.path.basename(f)[:-4]; d=pd.read_csv(f)
    d=d[d.planar_dev_deg.notna()].copy(); d['coh']=c
    frames.append(d[['smi','planar_dev_deg','coh']])
pool=pd.concat(frames,ignore_index=True)
print('pool with phi:',len(pool),dict(pool.coh.value_counts()))

N=2500
idx=rng.choice(len(pool),N,replace=False)
samp=pool.iloc[idx].reset_index(drop=True)
print('sample cohort mix:',dict(samp.coh.value_counts()))

gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
mw=[];fps=[];keep=[]
for i,s in enumerate(samp.smi):
    m=Chem.MolFromSmiles(s)
    if m is None: continue
    mw.append(Descriptors.MolWt(m))
    fps.append(np.frombuffer(gen.GetFingerprintAsNumPy(m).astype(np.uint8).tobytes(),dtype=np.uint8))
    keep.append(i)
samp=samp.iloc[keep].reset_index(drop=True)
X=np.array(fps,dtype=np.float32); mw=np.array(mw); phi=samp.planar_dev_deg.values.astype(float)
coh=samp.coh.values
print('usable molecules:',len(samp))

inter=X@X.T; pop=X.sum(1)
TC=inter/(pop[:,None]+pop[None,:]-inter+1e-12)
DMW=np.abs(mw[:,None]-mw[None,:])
DPHI=np.abs(phi[:,None]-phi[None,:])
SAME=coh[:,None]==coh[None,:]
iu=np.triu_indices(len(samp),1)
tc=TC[iu]; dmw=DMW[iu]; dphi=DPHI[iu]; same=SAME[iu]

def rep(label,mask):
    n=mask.sum()
    if n<5: print(f'  {label:<34} n={n:>7}   (too few)'); return
    d=dphi[mask]
    print(f'  {label:<34} n={n:>7}  median|dphi|={np.median(d):6.2f}  mean={d.mean():6.2f}  frac>20deg={(d>20).mean()*100:5.1f}%  frac>45={(d>45).mean()*100:5.1f}%')

sel=(dmw<=10)&(tc>=0.4)&(tc<=0.6)
print('\nPOOLED (all cohorts mixed) — reproduction of the claim:')
rep('ALL pairs (no filter)', np.ones_like(tc,bool))
rep('MW<=10 & TC 0.4-0.6 [THE CLAIM]', sel)
rep('  of which SAME-cohort', sel&same)
rep('  of which CROSS-cohort', sel&~same)
print(f'  cross-cohort share of the filtered set: {(sel&~same).sum()/sel.sum()*100:.1f}%')

print('\nWITHIN EACH COHORT SEPARATELY (MW<=10 & TC 0.4-0.6):')
for c in sorted(set(coh)):
    m=(coh[:,None]==c)&(coh[None,:]==c)
    rep(c, sel & m[iu])

print('\nCONTROL — random pairs within each cohort, NO TC/MW filter:')
for c in sorted(set(coh)):
    m=((coh[:,None]==c)&(coh[None,:]==c))[iu]
    rep(c, m)

print('\nTC bands, SAME-cohort only, MW<=10:')
for lo,hi in [(0.2,0.4),(0.4,0.6),(0.6,0.8),(0.8,1.01)]:
    rep(f'TC {lo}-{hi}', (dmw<=10)&(tc>=lo)&(tc<hi)&same)
