import sqlite3, numpy as np
DB='/Users/shaharharel/Documents/github/edit-small-mol/data/crem_db/chembl33_sa2_f5.db'
con=sqlite3.connect(f'file:{DB}?mode=ro',uri=True)
envs=[];mws=[]
for e,m in con.execute('select env, mw from radius3 order by env'):
    envs.append(e); mws.append(float(m))
mw=np.array(mws); envs=np.array(envs,dtype=object)
starts=[0]+[i for i in range(1,len(envs)) if envs[i]!=envs[i-1]]+[len(envs)]
sizes=np.diff(starts)
T=int((sizes.astype(np.int64)*(sizes-1)).sum())
def total(tol, strict=False):
    s=0
    for k in range(len(sizes)):
        a,b=starts[k],starts[k+1]
        if b-a<2: continue
        v=np.sort(mw[a:b]); n=len(v)
        side='left' if strict else 'right'
        j=np.searchsorted(v, v+tol, side=side)
        s+=int((j-np.arange(n)-1).sum())
    return 2*s
print(f'{"tol":>8} {"strict":>7} {"survive":>15} {"frac%":>9}')
for tol in [1,2,3,5,10]:
    for st in [False,True]:
        s=total(tol,st); print(f'{tol:>8} {str(st):>7} {s:>15,} {s/T*100:>8.4f}%')
# mw distribution sanity
print('mw range', mw.min(), mw.max(), 'mean', round(mw.mean(),2))
# per-radius headline table
for r in [1,2,3,4,5]:
    e2=[];m2=[]
    for e,m in con.execute(f'select env, mw from radius{r} order by env'):
        e2.append(e); m2.append(float(m))
    m2=np.array(m2); e2=np.array(e2,dtype=object)
    st=[0]+[i for i in range(1,len(e2)) if e2[i]!=e2[i-1]]+[len(e2)]
    sz=np.diff(st); TT=int((sz.astype(np.int64)*(sz-1)).sum())
    s=0
    for k in range(len(sz)):
        a,b=st[k],st[k+1]
        if b-a<2: continue
        v=np.sort(m2[a:b]); n=len(v)
        j=np.searchsorted(v,v+5.0,side='right'); s+=int((j-np.arange(n)-1).sum())
    s*=2
    print(f'radius{r}: rows={len(m2):,} env={len(sz):,} ordered_pairs={TT:,} dMW<=5 survive={s:,} ({s/TT*100 if TT else 0:.3f}%)')
