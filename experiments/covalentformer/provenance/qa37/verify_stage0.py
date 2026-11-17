import json, sys, numpy as np
RP='/Users/shaharharel/Documents/github/edit-small-mol'
sys.path.insert(0,RP+'/scripts'); sys.path.insert(0,RP+'/experiments/covalentformer')
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, Descriptors
RDLogger.DisableLog('rdApp.*')
from compute_planar_2d_e2 import _compute_2d_one
import steer_params as sp
from concurrent.futures import ProcessPoolExecutor
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
def job(r):
    p=Chem.MolFromSmiles(r['parent']); v=Chem.MolFromSmiles(r['variant'])
    if p is None or v is None: return None
    tc=DataStructs.TanimotoSimilarity(gen.GetFingerprint(p),gen.GetFingerprint(v))
    dmw=Descriptors.MolWt(v)-Descriptors.MolWt(p)
    pp=_compute_2d_one((0,r['parent'])).get('planar_dev_deg')
    vv=_compute_2d_one((0,r['variant'])).get('planar_dev_deg')
    return tc,dmw,pp,vv,sp.warhead_class(r['parent']),sp.warhead_class(r['variant'])
if __name__=='__main__':
    d=json.load(open(RP+'/experiments/covalentformer/results/stage0_crem_probe.json')); rows=d['rows']
    print('n_parents claimed %d actual %d | n_pairs claimed %d actual %d'
          %(d['n_parents'],len(set(r['parent'] for r in rows)),d['n_pairs'],len(rows)))
    with ProcessPoolExecutor(max_workers=12) as ex: out=list(ex.map(job,rows,chunksize=5))
    etc=[];emw=[];edp=[];epp=[];evp=[];ws=0;pf=0
    for r,o in zip(rows,out):
        if o is None: pf+=1; continue
        tc,dmw,pp,vv,wp,wv=o
        etc.append(abs(tc-r['tc'])); emw.append(abs(abs(dmw)-abs(r['dmw'])))
        if pp is not None and vv is not None:
            epp.append(abs(pp-r['p_phi'])); evp.append(abs(vv-r['v_phi'])); edp.append(abs(abs(pp-vv)-abs(r['dphi'])))
        ws += (wp==wv)
    f=lambda a:(np.max(a),np.mean(a),float(np.mean(np.array(a)<1e-9)))
    print('parse fails:',pf,' phi-defined pairs:',len(epp))
    print('tc     : max|err| %.2e mean %.2e exact %.4f'%f(etc))
    print('|dmw|  : max|err| %.2e mean %.2e exact %.4f'%f(emw))
    print('p_phi  : max|err| %.6f mean %.6f exact %.4f'%f(epp))
    print('v_phi  : max|err| %.6f mean %.6f exact %.4f'%f(evp))
    print('|dphi| : max|err| %.6f mean %.6f exact %.4f'%f(edp))
    print('warhead class UNCHANGED parent->variant: %d/%d = %.4f'%(ws,len(rows)-pf,ws/(len(rows)-pf)))
    tc=np.array([r['tc'] for r in rows]); dmw=np.array([abs(r['dmw']) for r in rows]); dphi=np.array([abs(r['dphi']) for r in rows])
    print('\nGATES: tc in [0.4,0.6] frac %.4f (min %.3f max %.3f) | |dmw|<=5 frac %.4f (max %.3f)'
          %(((tc>=0.4)&(tc<=0.6)).mean(),tc.min(),tc.max(),(dmw<=5).mean(),dmw.max()))
    print('|dphi|>20 in this MATCHED CReM cohort: %.4f  median|dphi| %.3f deg'%((dphi>20).mean(),np.median(dphi)))
