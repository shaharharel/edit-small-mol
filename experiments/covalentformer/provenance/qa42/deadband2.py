import sys, json, numpy as np, pandas as pd, itertools
from sklearn.model_selection import GroupKFold
REPO='/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer'
P=pd.read_csv(f'{REPO}/data/steer_smoke2/steer_pairs.csv'); y=P.extent_delta.values.astype(float)
A=np.load('/tmp/qa2/A.npy'); fin=np.load('/tmp/qa2/fin.npy'); keys=json.load(open('/tmp/qa2/MSkeys.json'))
best=np.load('/tmp/qa2/best2d.npy')[fin]
g=np.load('/tmp/qa2/g.npy')[fin]
K,N=A.shape
def lab(d,db): return np.where(d>db,2,np.where(d<-db,0,1))
def balacc(t,p):
    return np.mean([ (p[t==c]==c).mean() if (t==c).any() else np.nan for c in (0,1,2)])
rows=[]
for db in [0.25,0.5,0.75,0.9,1.0]:
    L=np.array([lab(A[k],db) for k in range(K)])
    base=L[0]
    n=np.array([(base==c).sum() for c in (0,1,2)],float)
    share=n/n.sum()
    flips=[(L[k]!=base).mean() for k in range(1,K)]
    allp=[(L[i]!=L[j]).mean() for i,j in itertools.combinations(range(K),2)]
    unan=(L==L[0]).all(axis=0)
    n_eff=9.0/np.sum(1.0/np.maximum(n,1e-9))
    # what a purely-2D classifier gets: threshold the 2D prediction at the same deadband
    p2d=lab(best,db)
    ba=balacc(base,p2d); acc=(p2d==base).mean()
    rows.append(dict(
        deadband=db, down=int(n[0]), same=int(n[1]), up=int(n[2]),
        pct_dsu='%d/%d/%d'%tuple(np.round(100*share)),
        flip_rate_redraw=float(np.mean(flips)), flip_allpairs=float(np.mean(allp)),
        unanimous=float(unan.mean()), maj_share=float(share.max()),
        acc_const=float(share.max()), balacc_const=1/3., n_eff_bal=float(n_eff),
        acc_2D=float(acc), balacc_2D=float(ba),
        n_unanim_informative=int((unan&(base!=1)).sum())))
D=pd.DataFrame(rows); pd.set_option('display.width',260)
print('multi-seed pairs used: %d (seeds %s)'%(N,keys))
print(D.to_string(index=False,float_format=lambda v:f'{v:.4f}'))
D.to_csv('/tmp/qa2/deadband_full.csv',index=False)
sd=A.std(axis=0,ddof=1)
print('\nacross-master-seed sd of ENSEMBLE-MEAN pair delta: mean %.4f  median %.4f  p90 %.4f A'%(sd.mean(),np.median(sd),np.percentile(sd,90)))
print('sd of pair delta itself: %.4f A'%A.mean(axis=0).std())
res=A.mean(axis=0)-best
print('sd of 2D-residual: %.4f A ; seed-noise sd of the mean: %.4f A'%(res.std(), (sd/np.sqrt(K)).mean()))
print('=> RELIABLE-AND-NOVEL component sd = sqrt(%.4f^2 - %.4f^2) = %.4f A'%(res.std(),(sd/np.sqrt(K)).mean(),
      np.sqrt(max(res.var()-((sd/np.sqrt(K))**2).mean(),0))))
