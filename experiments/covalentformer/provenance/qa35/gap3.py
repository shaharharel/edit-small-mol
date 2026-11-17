import json, numpy as np
np.random.seed(7)
D='/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer/results/gap_epoch/'
FILES=['conv_ep2','conv_ep11','ckpt_A_role_strat_ep2','ckpt_A_role_strat_s2_ep2','ckpt_A_role_strat_s3_ep2']
S={'EDIT_WARHEAD':'W','EDIT_LINKER':'L','EDIT_SCAFFOLD':'S','EDIT_DECORATION':'D'}
B=10000
for rf in ['role_v1']:
 for f in FILES:
    d=json.load(open(D+f+'.json'))
    L=np.array([r['loss'] for r in d['rows']],float)
    y=np.array([d['r2i'][r[rf]] for r in d['rows']],int)
    roles=[S[r] for r in d['roles']]; idx={r:i for i,r in enumerate(roles)}
    print('=====',f)
    # token main effect: mean loss under token j over ALL rows (and over rows where j is NOT the true role)
    mu=L.mean(0)
    mu_wrong=np.array([L[y!=j][:,j].mean() for j in range(4)])
    print('  token main effect (all rows):   '+' '.join(f'{roles[j]}={mu[j]:.4f}' for j in range(4)))
    print('  token main effect (wrong rows): '+' '.join(f'{roles[j]}={mu_wrong[j]:.4f}' for j in range(4)))
    print(f'  spread of wrong-token baselines: {mu_wrong.max()-mu_wrong.min():.4f} nats')
    # token-centered estimator using all 3 comparators
    Lc=L-mu_wrong[None,:]
    est={}
    for r,i in idx.items():
        Lr=Lc[y==i]; w=[j for j in range(4) if j!=i]
        g=Lr[:,w].mean(1)-Lr[:,i]
        n=len(g); bs=g[np.random.randint(0,n,(B,n))].mean(1)
        est[r]=(g.mean(),*np.percentile(bs,[2.5,97.5]))
    o=sorted(est,key=lambda r:-est[r][0])
    print('  TOKEN-CENTERED: '+'  '.join(f'{r}={est[r][0]:+.4f}[{est[r][1]:+.4f},{est[r][2]:+.4f}]' for r in o))
    print('  TOKEN-CENTERED order:',' > '.join(o))
    # W vs D centered contrast CI
    for a,b in [('W','D'),('S','L')]:
        ia,ib=idx[a],idx[b]
        ga=Lc[y==ia][:,[j for j in range(4) if j!=ia]].mean(1)-Lc[y==ia][:,ia]
        gb=Lc[y==ib][:,[j for j in range(4) if j!=ib]].mean(1)-Lc[y==ib][:,ib]
        bs=ga[np.random.randint(0,len(ga),(B,len(ga)))].mean(1)-gb[np.random.randint(0,len(gb),(B,len(gb)))].mean(1)
        lo,hi=np.percentile(bs,[2.5,97.5])
        print(f'    centered {a}-{b}: {ga.mean()-gb.mean():+.4f} [{lo:+.4f},{hi:+.4f}] excl0={lo>0 or hi<0}')
