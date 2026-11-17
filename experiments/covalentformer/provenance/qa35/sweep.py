import pandas as pd, numpy as np
from concurrent.futures import ProcessPoolExecutor
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.rdMolTransforms import GetDihedralDeg
RDLogger.DisableLog("rdApp.*")
PATT=Chem.MolFromSmarts("[CH2]=[CH]C(=O)N")
def run(a):
    smi,seed,mmff,ver,nconf=a
    try:
        mol=Chem.MolFromSmiles(smi)
        if mol is None: return np.nan
        ms=mol.GetSubstructMatches(PATT)
        if not ms: return np.nan
        m=ms[0]; b,a_,c,n=int(m[0]),int(m[1]),int(m[2]),int(m[4])
        mh=Chem.AddHs(mol)
        p={'v3':AllChem.ETKDGv3,'v2':AllChem.ETKDGv2,'etkdg':AllChem.ETKDG}[ver]()
        p.randomSeed=seed
        if AllChem.EmbedMolecule(mh,p)!=0:
            p.useRandomCoords=True
            if AllChem.EmbedMolecule(mh,p)!=0: return np.nan
        if mmff:
            try: AllChem.MMFFOptimizeMolecule(mh,maxIters=mmff)
            except Exception: pass
        d=abs(float(GetDihedralDeg(mh.GetConformer(),b,a_,c,n)))
        return min(d,abs(180.0-d))
    except Exception: return np.nan
if __name__=='__main__':
    st=pd.read_csv('/Users/shaharharel/Documents/github/edit-small-mol/paper/reproducibility/metrics/planar_2d/covalentformer.csv')
    ok=st[st.msg=='ok'].head(800)
    tgt=ok.planar_dev_deg.values.astype(float); smis=ok.smi.tolist()
    variants=[]
    for seed in [42,0,-1,1,123,2024,7]:
        variants.append((f'ETKDGv3 seed={seed} MMFF200',seed,200,'v3'))
    variants+= [('ETKDGv3 seed=42 noMMFF',42,0,'v3'),('ETKDGv3 seed=42 MMFF1000',42,1000,'v3'),
                ('ETKDGv2 seed=42 MMFF200',42,200,'v2'),('ETKDG   seed=42 MMFF200',42,200,'etkdg')]
    print(f"{'variant':<28}{'n':>6}{'corr':>8}{'exact1e-6':>11}{'MAE':>8}{'mean':>8}{'median':>8}")
    print(f"{'STORED':<28}{len(tgt):>6}{'':>8}{'':>11}{'':>8}{tgt.mean():>8.3f}{np.median(tgt):>8.3f}")
    for name,seed,mmff,ver in variants:
        with ProcessPoolExecutor(max_workers=10) as ex:
            r=np.array(list(ex.map(run,[(s,seed,mmff,ver,1) for s in smis],chunksize=20)))
        m=~np.isnan(r)&~np.isnan(tgt); e=np.abs(r[m]-tgt[m])
        print(f'{name:<28}{m.sum():>6}{np.corrcoef(r[m],tgt[m])[0,1]:>8.4f}{(e<1e-6).mean()*100:>10.1f}%{e.mean():>8.3f}{r[m].mean():>8.3f}{np.median(r[m]):>8.3f}')
