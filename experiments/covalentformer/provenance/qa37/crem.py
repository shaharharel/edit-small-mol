import sqlite3, numpy as np, time
DB='/Users/shaharharel/Documents/github/edit-small-mol/data/crem_db/chembl33_sa2_f5.db'
con=sqlite3.connect(f'file:{DB}?mode=ro',uri=True)
t0=time.time()
cur=con.execute('select env, mw from radius3 order by env')
envs=[];mws=[]
for e,m in cur:
    envs.append(e); mws.append(float(m) if m is not None else np.nan)
mw=np.array(mws); print('loaded',len(mw),'rows in',round(time.time()-t0,1),'s','nan_mw=',int(np.isnan(mw).sum()))
# group boundaries (envs already sorted)
envs=np.array(envs,dtype=object)
starts=[0]+[i for i in range(1,len(envs)) if envs[i]!=envs[i-1]]+[len(envs)]
sizes=np.diff(starts)
print('n_groups',len(sizes),'sum sizes',sizes.sum())
ordered=(sizes.astype(np.int64)*(sizes-1)).sum()
print(f'TOTAL ordered within-env pairs = {ordered:,}  ({ordered/1e9:.4f} B)')
print(f'  unordered = {ordered//2:,}')
print('  group size: max',sizes.max(),'mean',round(sizes.mean(),2),'median',int(np.median(sizes)))

def count_within(v, tol=5.0):
    v=np.sort(v); n=len(v)
    # number of UNORDERED pairs with |diff|<=tol
    j=np.searchsorted(v, v+tol, side='right')   # for each i, last index with v<=v[i]+tol
    return int((j-np.arange(n)-1).sum())

surv=np.zeros(len(sizes),dtype=np.int64); tot=np.zeros(len(sizes),dtype=np.int64)
t0=time.time()
for k in range(len(sizes)):
    a,b=starts[k],starts[k+1]; v=mw[a:b]
    n=len(v); tot[k]=n*(n-1)
    if n<2: continue
    surv[k]=2*count_within(v)
print('exact survival computed in',round(time.time()-t0,1),'s')
S=surv.sum(); T=tot.sum()
print(f'EXACT |dMW|<=5 surviving ordered pairs = {S:,}  ({S/1e6:.1f} M)')
print(f'EXACT survival fraction = {S/T*100:.4f}%  (T={T:,})')
np.save('/tmp/qa2/sizes.npy',sizes); np.save('/tmp/qa2/surv.npy',surv); np.save('/tmp/qa2/tot.npy',tot)

# --- how the 300-largest extrapolation behaves ---
order=np.argsort(-sizes)
for K in [100,300,1000,5000]:
    sel=order[:K]
    f=surv[sel].sum()/tot[sel].sum()
    print(f'  top-{K} largest groups: survival={f*100:.4f}%  -> extrapolated total={f*T/1e6:.1f} M  (true {S/1e6:.1f} M, err {(f*T/S-1)*100:+.1f}%)')
# random sample of env groups
rng=np.random.default_rng(1234)
for K in [300,3000]:
    for rep in range(3):
        sel=rng.choice(len(sizes),K,replace=False)
        d=tot[sel].sum()
        f=surv[sel].sum()/d if d else 0
        print(f'  random {K} groups (rep{rep}): survival={f*100:.4f}% -> {f*T/1e6:.1f} M (err {(f*T/S-1)*100:+.1f}%)')
# by size decile
q=np.argsort(sizes)
print('  survival by group-size decile (small->large):')
for i in range(10):
    sel=q[int(i*len(q)/10):int((i+1)*len(q)/10)]
    d=tot[sel].sum()
    print(f'    decile {i}: sizes {sizes[sel].min()}-{sizes[sel].max()}, pairs {d:,}, survival={(surv[sel].sum()/d*100 if d else 0):.4f}%')
