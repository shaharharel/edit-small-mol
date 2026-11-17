"""Oracle / no-steering floor on the REALISED variants-per-parent distribution.

DEFINITIONS (stated because the k-sweep comment in build_steer_pairs.py has no producer):
  achievable pool for a parent = extent_delta of every variant of that parent IN THIS DATASET.
  requested c ~ empirical marginal of extent_delta over all rows (R draws per row, seeded).
  floor_row  = E_v~Uniform(pool) |delta_v - c|      (no steering: pick a random variant)
  oracle_row = min_{v in pool} |delta_v - c|        (best available variant)
Both are averaged over rows, so a parent with k variants gets weight k -- matching how the
trainer sees the data. A parent-weighted variant is also reported.
"""
import sys, os, json, numpy as np, pandas as pd
REPO='/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer'
R=200; SEED=20260915

def analyse(ds):
    p=f'{REPO}/data/{ds}/steer_pairs.csv'
    if not os.path.exists(p): return None
    P=pd.read_csv(p)
    d=P.extent_delta.values.astype(float)
    pools=[g.values.astype(float) for _,g in P.groupby('parent').extent_delta]
    kk=np.array([len(x) for x in pools])
    rng=np.random.default_rng(SEED)
    out={'dataset':ds,'n_rows':len(P),'n_parents':len(pools),
         'k_mean':float(kk.mean()),'k_median':float(np.median(kk)),
         'k_p10':float(np.percentile(kk,10)),'k_p90':float(np.percentile(kk,90)),
         'k_max':int(kk.max()),'frac_k_eq_1':float((kk==1).mean()),
         'frac_rows_in_k1_parents':float(kk[kk==1].sum()/kk.sum()),
         'y_sd':float(d.std()),'y_mad':float(np.abs(d-d.mean()).mean())}
    # requests from the empirical marginal
    fl_r=[];or_r=[];fl_p=[];or_p=[]
    for pool in pools:
        c=rng.choice(d,size=R,replace=True)
        A=np.abs(pool[None,:]-c[:,None])          # R x k
        f=A.mean(axis=1).mean(); o=A.min(axis=1).mean()
        fl_r.append(f*len(pool)); or_r.append(o*len(pool)); fl_p.append(f); or_p.append(o)
    nt=kk.sum()
    out['floor_rowweighted']=float(np.sum(fl_r)/nt);  out['oracle_rowweighted']=float(np.sum(or_r)/nt)
    out['floor_parentweighted']=float(np.mean(fl_p)); out['oracle_parentweighted']=float(np.mean(or_p))
    out['gap_rowweighted']=out['floor_rowweighted']-out['oracle_rowweighted']
    out['headroom_frac']=out['gap_rowweighted']/out['floor_rowweighted']
    # k-sweep ON THIS DATA: restrict to parents with >=k, subsample k
    sweep={}
    for k in [1,2,4,8,16,20]:
        sel=[x for x in pools if len(x)>=k]
        if len(sel)<10: sweep[str(k)]=None; continue
        rr=np.random.default_rng(SEED+k); fs=[];os_=[]
        for pool in sel:
            sub=rr.choice(pool,size=k,replace=False)
            c=rr.choice(d,size=R,replace=True)
            A=np.abs(sub[None,:]-c[:,None])
            fs.append(A.mean(axis=1).mean()); os_.append(A.min(axis=1).mean())
        sweep[str(k)]={'n_parents_with_k':len(sel),'oracle':float(np.mean(os_)),'floor':float(np.mean(fs))}
    out['k_sweep_on_this_data']=sweep
    return out

RES=[]
for ds in ['steer_smoke2','steer_smoke3','steer_k8']:
    r=analyse(ds)
    if r is None: print(f'\n########## {ds}: ABSENT'); continue
    RES.append(r)
    print(f"\n########## {r['dataset']}: {r['n_rows']} rows / {r['n_parents']} parents")
    print(f"  variants per parent: mean {r['k_mean']:.2f}  median {r['k_median']:.0f}  "
          f"p10 {r['k_p10']:.0f}  p90 {r['k_p90']:.0f}  max {r['k_max']}  "
          f"frac(k==1) {r['frac_k_eq_1']:.3f}  rows in k==1 parents {r['frac_rows_in_k1_parents']:.3f}")
    print(f"  extent_delta sd {r['y_sd']:.4f}")
    print(f"  ROW-WEIGHTED    floor {r['floor_rowweighted']:.4f}  oracle {r['oracle_rowweighted']:.4f}  "
          f"gap {r['gap_rowweighted']:.4f}  ({100*r['headroom_frac']:.1f}% of floor)")
    print(f"  PARENT-WEIGHTED floor {r['floor_parentweighted']:.4f}  oracle {r['oracle_parentweighted']:.4f}")
    print('  k-sweep measured on THIS data (parents with >=k, k subsampled):')
    for k,v in r['k_sweep_on_this_data'].items():
        if v: print(f'    k={k:<3s} n_parents={v["n_parents_with_k"]:<5d} oracle {v["oracle"]:.4f}  floor {v["floor"]:.4f}')
        else: print(f'    k={k:<3s} too few parents')
json.dump(RES,open('/tmp/qa39res/oracle_floor.json','w'),indent=1)
print('\nwritten /tmp/qa39res/oracle_floor.json')
