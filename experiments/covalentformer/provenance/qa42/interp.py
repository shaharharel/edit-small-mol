import sys, json, numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
import warnings; warnings.filterwarnings('ignore')
REPO='/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer'
P=pd.read_csv(f'{REPO}/data/steer_smoke2/steer_pairs.csv'); y=P.extent_delta.values.astype(float)
X=np.load('/tmp/qa2/Xfull.npy'); keys=json.load(open('/tmp/qa2/keys2.json')); g=np.load('/tmp/qa2/g.npy')
best=np.load('/tmp/qa2/stack.npy')
def r2(a,b): return 1-((a-b)**2).sum()/((a-a.mean())**2).sum()
res=y-best
print('2D stack R2 = %+.4f ; residual sd = %.4f A (y sd %.4f)'%(r2(y,best),res.std(),y.std()))
# can ANY nonlinear model on the SAME 2D features still predict the residual? (saturation test)
pred=np.zeros(len(res))
for tr,te in GroupKFold(n_splits=5).split(X,res,g):
    pred[te]=HistGradientBoostingRegressor(max_iter=400,learning_rate=0.05,max_depth=4,
        min_samples_leaf=15,l2_regularization=1.0,random_state=0).fit(X[tr],res[tr]).predict(X[te])
print('GBM on the SAME 2D features -> residual : scaffold-disjoint R2 = %+.4f  (saturation test)'%r2(res,pred))
INTERP=['rotb','fused_atoms','branch','branch4','rings','arom_rings','ali_rings','fcsp3','spiro',
        'bridge','amide','maxring','ring_frac_on_path','kappa2','kappa3','balabanJ','heavy','diam',
        'proj_A','path_nbonds','tpsa','hbd','wiener_norm','ecc_std']
print('\nSpearman: 2D-RESIDUAL vs medicinal-chemistry-recognisable deltas (n=%d, Bonferroni m=%d)'%(len(res),len(INTERP)))
out=[]
for k in INTERP:
    v=X[:,keys.index(k)]
    rs,ps=stats.spearmanr(v,res); ra,pa=stats.spearmanr(np.abs(v),np.abs(res))
    out.append((k,rs,ps,ra,pa))
for k,rs,ps,ra,pa in sorted(out,key=lambda t:-abs(t[1])):
    s='***' if ps<0.05/len(INTERP) else ''
    print('  %-20s rho=%+.3f p=%.3g %-3s | |d| vs |res|: rho=%+.3f p=%.3g'%(k,rs,ps,s,ra,pa))
