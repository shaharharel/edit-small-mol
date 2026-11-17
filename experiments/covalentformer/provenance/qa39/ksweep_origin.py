"""Is the filed k-sweep (k=1 1.265, k=2 0.870, k=8 0.412, k=20 0.268, floor 1.257)
reproducible by drawing the k candidate variants IID FROM THE MARGINAL extent_delta
distribution (i.e. ignoring within-parent correlation)? If yes, the filed sweep is an
OPTIMISTIC bound, because within-parent spread is narrower than the marginal."""
import numpy as np, pandas as pd
REPO='/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer'
for ds in ['steer_smoke2','steer_smoke3']:
    P=pd.read_csv(f'{REPO}/data/{ds}/steer_pairs.csv'); d=P.extent_delta.values.astype(float)
    # within-parent vs total variance
    gm=P.groupby('parent').extent_delta
    within=float(np.mean([g.var(ddof=0) for _,g in gm if len(g)>1]))
    print(f'\n### {ds}: n={len(P)} sd(extent_delta)={d.std():.4f}')
    print(f'    mean WITHIN-parent variance {within:.4f} vs TOTAL {d.var():.4f} '
          f'-> within/total = {within/d.var():.3f}')
    rng=np.random.default_rng(20260915); N=200000
    print('     k   oracle(iid-marginal)   floor')
    for k in [1,2,4,8,16,20]:
        cand=rng.choice(d,size=(N,k),replace=True)
        c=rng.choice(d,size=N,replace=True)
        A=np.abs(cand-c[:,None])
        print(f'    {k:3d}        {A.min(axis=1).mean():.4f}          {A.mean(axis=1).mean():.4f}')
print('\nFILED (build_steer_pairs.py:53, NO PRODUCER ON DISK):')
print('    k=1 1.265  k=2 0.870  k=8 0.412  k=20 0.268   random-variant floor 1.257')
