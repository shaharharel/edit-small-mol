"""Run the SAME control on the REAL pair source: the 295 CReM scaffold-swap pairs on disk."""
import json,sys,numpy as np
RP='/Users/shaharharel/Documents/github/edit-small-mol'
sys.path.insert(0,RP+'/experiments/covalentformer')
from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
import steer_params as sp
from concurrent.futures import ProcessPoolExecutor
def E(s): return sp.fragment_extent(s)
if __name__=='__main__':
    rows=json.load(open(RP+'/experiments/covalentformer/results/stage0_crem_probe.json'))['rows']
    smis=sorted(set([r['parent'] for r in rows]+[r['variant'] for r in rows]))
    with ProcessPoolExecutor(max_workers=12) as ex: vals=list(ex.map(E,smis,chunksize=5))
    M=dict(zip(smis,vals))
    dE=[];tc=[];dmw=[]
    for r in rows:
        a,b=M.get(r['parent']),M.get(r['variant'])
        if a is None or b is None: continue
        dE.append(abs(a-b)); tc.append(r['tc']); dmw.append(abs(r['dmw']))
    dE=np.array(dE);tc=np.array(tc);dmw=np.array(dmw)
    print('CReM pairs with extent defined on both ends: %d/%d'%(len(dE),len(rows)))
    m=(dmw<=5)&(tc>=0.4)&(tc<=0.6)
    def s(v,n):
        print('  %-26s n=%3d  median|dE| %.3f  mean %.3f  >1A %.1f%%  >2A %.1f%%'%(n,len(v),np.median(v),v.mean(),100*(v>1).mean(),100*(v>2).mean()))
    s(dE[m],'MW+TC MATCHED'); s(dE[~m],'NOT matched'); s(dE,'ALL CReM pairs')
    s(dE[dmw<=5],'MW-matched only'); s(dE[(tc>=0.4)&(tc<=0.6)],'TC-matched only')
    r=np.random.RandomState(0); dif=[]
    for _ in range(4000):
        a=r.choice(np.flatnonzero(m),m.sum(),replace=True); b=r.choice(np.flatnonzero(~m),(~m).sum(),replace=True)
        dif.append(np.median(dE[a])-np.median(dE[b]))
    dif=np.array(dif); print('  BOOTSTRAP matched-minus-unmatched median = %+.3f A  95%%CI [%+.3f, %+.3f]'%(dif.mean(),np.percentile(dif,2.5),np.percentile(dif,97.5)))
    # how does this compare to the SEED noise floor on a pair (2*var_noise -> sd)
    print('\n  seed-noise sd on a single pair delta = %.3f A (from 2 x within-molecule var 1.546)'%np.sqrt(2*1.546))
