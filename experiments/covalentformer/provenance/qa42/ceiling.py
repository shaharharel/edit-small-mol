import json, numpy as np, pandas as pd
A=np.load('/tmp/qa2/A.npy'); best=np.load('/tmp/qa2/best2d.npy')
K,N=A.shape
def lab(d,db): return np.where(d>db,2,np.where(d<-db,0,1))
def balacc(t,p): return np.nanmean([ (p[t==c]==c).mean() if (t==c).any() else np.nan for c in (0,1,2)])
print('deadband | seed-to-seed AGREEMENT (empirical ceiling) | 2D acc | 2D/ceiling | 2D balacc | seed-seed balacc')
for db in [0.25,0.5,0.75,0.9,1.0]:
    L=np.array([lab(A[k],db) for k in range(K)])
    agree=np.mean([(L[i]==L[j]).mean() for i in range(K) for j in range(K) if i<j])
    bal_ss=np.mean([balacc(L[i],L[j]) for i in range(K) for j in range(K) if i!=j])
    p2=lab(best,db); acc=(p2==L[0]).mean(); bal=balacc(L[0],p2)
    print(' %5.2f   |   %.4f   | %.4f | %5.1f%% | %.4f | %.4f'%(db,agree,acc,100*acc/agree,bal,bal_ss))
# novel component vs the deadband
rm=A.mean(axis=0); res=rm-best
sd_seed=A.std(axis=0,ddof=1); noise=(sd_seed/np.sqrt(K))
sd_novel=np.sqrt(max(res.var()-(noise**2).mean(),0))
print('\nRELIABLE-AND-NOVEL component: sd = %.4f A'%sd_novel)
for db in [0.5,0.9]:
    from scipy.stats import norm
    p=2*(1-norm.cdf(db/sd_novel))
    print('  P(|novel| > %.2f A deadband) = %.3f   -> on %.0f%% of pairs the non-topological part'
          ' cannot move the label on its own'%(db,p,100*(1-p)))
print('\nfraction of TOTAL pair-delta variance that is:')
v=rm.var()
print('  2D-predictable        %.1f%%'%(100*(v-res.var())/v))
print('  seed noise            %.1f%%'%(100*(noise**2).mean()/v))
print('  reliable AND novel    %.1f%%'%(100*sd_novel**2/v))
