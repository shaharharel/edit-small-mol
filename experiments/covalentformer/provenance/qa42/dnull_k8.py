import sys; sys.path.insert(0,'/tmp/qa2')
import numpy as np, pandas as pd
from dnull import comps_of, build_features, fit_eval, scaf, r2
import dnull
from sklearn.model_selection import GroupKFold
dnull.LAM = np.logspace(-2,5,12)   # coarser grid: 12 lambdas, same span where the optima sat
P='/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer/data/steer_k8/steer_pairs.csv'
d=pd.read_csv(P); d=d[d.extent_delta.notna()].reset_index(drop=True)
y=d.extent_delta.values.astype(float)
g_comp=d['_comp'].values; g_par=d.parent.values
g_scaf=np.array([scaf(a) for a in d.parent.values])
F=build_features(d,2048)
print('k8 n=%d  n_comp=%d  n_par=%d  n_scaf=%d  y sd %.4f'%(len(d),len(set(g_comp)),len(set(g_par)),len(set(g_scaf)),y.std()),flush=True)
CHEAP=['one_int','heavy_bond','heavy_bond_rot','murcko_id','one_int_plus_heavy']
for cname,groups in [('C1_comp_5fold',g_comp),('C3_parent_5fold',g_par),('C4_scaffold_5fold',g_scaf)]:
    gkf=GroupKFold(n_splits=5); res={k:[] for k in CHEAP}
    for itr,ite in gkf.split(np.zeros(len(y)),y,groups=groups):
        for k in CHEAP:
            s,_=fit_eval(F[k][itr],y[itr],groups[itr],F[k][ite],y[ite]); res[k].append(s)
    print('-- %s'%cname,flush=True)
    for k in CHEAP: print('   %-20s R2 %+.4f (fold sd %.4f)'%(k,np.mean(res[k]),np.std(res[k])),flush=True)
# ECFP4 only on the component-disjoint construction
gkf=GroupKFold(n_splits=5)
for k in ['ecfp4_delta','ecfp4_plus_one_int']:
    v=[]
    for itr,ite in gkf.split(np.zeros(len(y)),y,groups=g_comp):
        s,_=fit_eval(F[k][itr],y[itr],g_comp[itr],F[k][ite],y[ite]); v.append(s)
    print('-- C1_comp_5fold  %-20s R2 %+.4f (fold sd %.4f)'%(k,np.mean(v),np.std(v)),flush=True)
# shipped split + shuffled-y control
itr=np.where(d.split.values=='train')[0]; ite=np.where(d.split.values=='valid')[0]
print('-- C5_shipped_split (train %d / valid %d)'%(len(itr),len(ite)),flush=True)
for k in CHEAP+['ecfp4_delta']:
    s,_=fit_eval(F[k][itr],y[itr],g_comp[itr],F[k][ite],y[ite]); print('   %-20s R2 %+.4f'%(k,s),flush=True)
rng=np.random.default_rng(0); ys=rng.permutation(y); v=[]
for itr,ite in gkf.split(np.zeros(len(y)),y,groups=g_comp):
    s,_=fit_eval(F['one_int'][itr],ys[itr],g_comp[itr],F['one_int'][ite],ys[ite]); v.append(s)
print('-- C7_shuffled_y one_int R2 %+.4f'%np.mean(v),flush=True)
