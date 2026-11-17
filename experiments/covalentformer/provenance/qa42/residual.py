import sys, json, numpy as np, pandas as pd, itertools
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
import warnings; warnings.filterwarnings('ignore')
REPO='/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer'
P=pd.read_csv(f'{REPO}/data/steer_smoke2/steer_pairs.csv'); y=P.extent_delta.values.astype(float)
X=np.load('/tmp/qa2/Xfull.npy'); keys=json.load(open('/tmp/qa2/keys2.json')); g=np.load('/tmp/qa2/g.npy')
stack=np.load('/tmp/qa2/stack.npy'); rd=np.load('/tmp/qa2/oof_ridge_desc.npy')
def r2(a,b): return 1-((a-b)**2).sum()/((a-a.mean())**2).sum()
print('2D stack R2=%.4f   ridge_desc R2=%.4f'%(r2(y,stack),r2(y,rd)))
best = stack if r2(y,stack)>=r2(y,rd) else rd
res = y - best
print('residual: sd=%.4f  (y sd=%.4f)  var share=%.4f'%(res.std(),y.std(),res.var()/y.var()))

# ---------- (i) IS THE RESIDUAL RELIABLE ACROSS MASTER SEEDS? ----------
S=pd.read_csv('/tmp/qa2/extent_multiseed.csv').set_index('smi')
sd_cols=[c for c in S.columns]
ok=(P.parent.isin(S.index)&P.variant.isin(S.index)).values
DL={'s20260915':y.copy()}
for c in sd_cols:
    v=np.full(len(P),np.nan)
    v[ok]=S.loc[P.variant[ok],c].values - S.loc[P.parent[ok],c].values
    DL[c]=v
keys_s=list(DL); A=np.array([DL[k] for k in keys_s])
fin=np.isfinite(A).all(axis=0)
A=A[:,fin]; best_f=best[fin]; g_f=g[fin]; Xf=X[fin]; Pf=P[fin].reset_index(drop=True)
print('\nusable multi-seed pairs: %d / %d   seeds=%s'%(fin.sum(),len(P),keys_s))
def icc11(M):
    k,n=M.shape; gm=M.mean()
    msb=k*((M.mean(axis=0)-gm)**2).sum()/(n-1); msw=((M-M.mean(axis=0))**2).sum()/(n*(k-1))
    return (msb-msw)/(msb+(k-1)*msw)
print('RAW pair-delta   ICC(1,1) across %d master seeds = %.4f'%(len(keys_s),icc11(A)))
R=A-best_f                                    # residual under each seed (2D pred is seed-free)
print('RESIDUAL         ICC(1,1) across %d master seeds = %.4f'%(len(keys_s),icc11(R)))
for i,j in itertools.combinations(range(len(keys_s)),2):
    print('   raw corr %s/%s=%+.4f   residual corr=%+.4f'%(keys_s[i],keys_s[j],
          np.corrcoef(A[i],A[j])[0,1], np.corrcoef(R[i],R[j])[0,1]))
sd_seed=A.std(axis=0,ddof=1)
print('across-seed sd of pair-delta: mean %.4f  median %.4f A'%(sd_seed.mean(),np.median(sd_seed)))

# ---------- (ii) IS THE RESIDUAL 2D-PREDICTABLE (nonlinearly)?  ----------
rm=A.mean(axis=0)-best_f      # seed-averaged residual: less noise
pred=np.zeros(len(rm))
for tr,te in GroupKFold(n_splits=5).split(Xf,rm,g_f):
    pred[te]=HistGradientBoostingRegressor(max_iter=400,learning_rate=0.05,max_depth=4,
        min_samples_leaf=15,l2_regularization=1.0,random_state=0).fit(Xf[tr],rm[tr]).predict(Xf[te])
print('\nGBM on the SAME 2D features -> seed-averaged residual: scaffold-disjoint R2 = %+.4f'%r2(rm,pred))

# ---------- (iii) IS THE RESIDUAL CHEMICALLY INTERPRETABLE? ----------
INTERP=['rotb','fused_atoms','branch','branch4','rings','arom_rings','ali_rings','fcsp3',
        'spiro','bridge','amide','maxring','ring_frac_on_path','kappa2','kappa3','balabanJ',
        'heavy','diam','proj_A','tpsa','hbd']
print('\nSpearman of SEED-AVERAGED RESIDUAL vs interpretable 2D deltas (n=%d):'%len(rm))
out=[]
for k in INTERP:
    v=Xf[:,keys.index(k)]
    rs,ps=stats.spearmanr(v,rm); ra,pa=stats.spearmanr(np.abs(v),np.abs(rm))
    out.append((k,rs,ps,ra,pa))
out.sort(key=lambda t:-abs(t[1]))
for k,rs,ps,ra,pa in out:
    star='***' if ps<0.001/len(INTERP) else ('*' if ps<0.05/len(INTERP) else '')
    print('  %-20s rho(res)=%+.3f p=%.2g %-3s | rho(|d|,|res|)=%+.3f p=%.2g'%(k,rs,ps,star,ra,pa))

# ---------- (iv) IS THE RESIDUAL JUST NOISE-PRONE ROWS? ----------
rs,ps=stats.spearmanr(sd_seed,np.abs(rm))
print('\ncorr( across-seed sd , |residual| ) = %+.4f  p=%.2g   <- if high, the residual is noise'%(rs,ps))
rs2,ps2=stats.spearmanr(sd_seed,np.abs(A.mean(axis=0)))
print('corr( across-seed sd , |pair delta| ) = %+.4f  p=%.2g'%(rs2,ps2))

# variance decomposition
vy=A.mean(axis=0).var(); vn=(sd_seed**2).mean()/len(keys_s)
print('\nVARIANCE BUDGET on the %d multi-seed pairs (ensemble-mean delta):'%len(rm))
print('  total observed var            %.4f'%A.mean(axis=0).var())
print('  seed noise var (of the mean)  %.4f  (%.1f%%)'%(vn,100*vn/vy))
ex=vy-rm.var()
print('  explained by 2D               %.4f  (%.1f%%)'%(ex,100*ex/vy))
print('  residual var                  %.4f  (%.1f%%)'%(rm.var(),100*rm.var()/vy))
print('  RELIABLE & NOT-2D-PREDICTABLE %.4f  (%.1f%% of total)'%(rm.var()-vn,100*(rm.var()-vn)/vy))

# extremes
idx=np.argsort(rm)
print('\n5 most NEGATIVE residual pairs (2D over-predicts extent gain):')
for i in idx[:5]: print('  res=%+.2f  d=%+.2f pred=%+.2f | %s -> %s'%(rm[i],A.mean(axis=0)[i],best_f[i],Pf.parent[i][:52],Pf.variant[i][:52]))
print('5 most POSITIVE residual pairs:')
for i in idx[-5:]: print('  res=%+.2f  d=%+.2f pred=%+.2f | %s -> %s'%(rm[i],A.mean(axis=0)[i],best_f[i],Pf.parent[i][:52],Pf.variant[i][:52]))
np.save('/tmp/qa2/A.npy',A); np.save('/tmp/qa2/fin.npy',fin); np.save('/tmp/qa2/best2d.npy',best)
