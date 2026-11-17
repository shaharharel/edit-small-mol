import sys, json, numpy as np, pandas as pd, os
REPO='/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer'
P=pd.read_csv(f'{REPO}/data/steer_smoke2/steer_pairs.csv'); y=P.extent_delta.values.astype(float)
DBS=[0.25,0.5,0.75,0.9,1.0]
def lab(d,db): return np.where(d> db,'up',np.where(d< -db,'down','same'))
MS = None
if os.path.exists('/tmp/qa2/extent_multiseed.csv'):
    S=pd.read_csv('/tmp/qa2/extent_multiseed.csv').set_index('smi')
    cols=[c for c in S.columns]
    ok = P.parent.isin(S.index) & P.variant.isin(S.index)
    MS = {}
    for c in cols:
        dv = S.loc[P.variant[ok], c].values - S.loc[P.parent[ok], c].values
        MS[c]=dv
    MS['s20260915']=y[ok.values]
    MS['_n']=int(ok.sum())
    for k in list(MS):
        if k.startswith('s'):
            m=np.isfinite(MS[k]); 
    # common finite mask
    keys=[k for k in MS if k.startswith('s')]
    fin=np.ones(MS['_n'],bool)
    for k in keys: fin &= np.isfinite(MS[k])
    for k in keys: MS[k]=MS[k][fin]
    print('multiseed pairs usable: %d of %d  (seeds: %s)'%(fin.sum(),len(P),keys))

rows=[]
for db in DBS:
    L=lab(y,db); vc=pd.Series(L).value_counts()
    n=np.array([vc.get(c,0) for c in ['down','same','up']],float)
    share=n/n.sum(); maj=share.max()
    # balanced accuracy of the best CONSTANT predictor = 1/3 by construction
    bal_const=1/3
    # effective class-balanced sample size: n s.t. a balanced design has the same
    # variance for a macro-averaged (balanced) accuracy estimate:  n_eff = 9 / sum(1/n_k)
    n_eff = 9.0/np.sum(1.0/np.maximum(n,1e-9)) if (n>0).all() else 0.0
    r=dict(deadband=db, down=int(n[0]), same=int(n[1]), up=int(n[2]),
           pct='%d/%d/%d'%tuple(round(100*s) for s in share),
           majority_share=maj, acc_const_majority=maj, balacc_const=bal_const,
           n_eff_balanced=n_eff)
    if MS is not None:
        keys=[k for k in MS if k.startswith('s')]
        base=lab(MS['s20260915'],db)
        flips=[]
        for k in keys:
            if k=='s20260915': continue
            flips.append((lab(MS[k],db)!=base).mean())
        # also all-pairs-of-seeds mean
        allp=[]
        for i in range(len(keys)):
            for j in range(i+1,len(keys)):
                allp.append((lab(MS[keys[i]],db)!=lab(MS[keys[j]],db)).mean())
        # 3-way unanimity
        Ls=np.array([lab(MS[k],db) for k in keys])
        unan=(Ls==Ls[0]).all(axis=0).mean()
        r['flip_vs_shipped']=float(np.mean(flips))
        r['flip_allseedpairs']=float(np.mean(allp))
        r['unanimous_3seed']=float(unan)
        # informative (non-'same') rows that survive unanimously
        inf_un = ((Ls==Ls[0]).all(axis=0) & (Ls[0]!='same')).mean()
        r['unanimous_AND_informative']=float(inf_un)
        r['n_unanim_informative']=int(((Ls==Ls[0]).all(axis=0)&(Ls[0]!='same')).sum())
    rows.append(r)
D=pd.DataFrame(rows)
pd.set_option('display.width',250)
print(D.to_string(index=False,float_format=lambda v:f'{v:.4f}'))
D.to_csv('/tmp/qa2/deadband_table.csv',index=False)
if MS is not None:
    keys=[k for k in MS if k.startswith('s')]
    A=np.array([MS[k] for k in keys])
    print('\nacross-master-seed sd of pair delta (mean over pairs): %.4f A'%A.std(axis=0,ddof=1).mean())
    import itertools
    cc=[np.corrcoef(A[i],A[j])[0,1] for i,j in itertools.combinations(range(len(keys)),2)]
    print('pairwise corr between seeds:',[f'{c:.4f}' for c in cc])
    # ICC(2,1) one-way random effects on pair-delta
    k=A.shape[0]; n=A.shape[1]
    gm=A.mean(); msb=n and (k*((A.mean(axis=0)-gm)**2).sum()/(n-1)); msw=((A-A.mean(axis=0))**2).sum()/(n*(k-1))
    icc=(msb-msw)/(msb+(k-1)*msw)
    print('ICC(1,1) single-seed pair-delta = %.4f ; ICC(1,k=%d) ensemble = %.4f'%(icc,k,(msb-msw)/msb))
    np.save('/tmp/qa2/MS.npy',A); json.dump(keys,open('/tmp/qa2/MSkeys.json','w'))
    # save the row mask
