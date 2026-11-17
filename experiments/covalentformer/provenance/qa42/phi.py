"""Independent reimplementation of the documented planar-phi algorithm.
Not imported from the repo: written from the spec in compute_planar_2d_e2.py."""
import sys, os, glob, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.rdMolTransforms import GetDihedralDeg
RDLogger.DisableLog("rdApp.*")
PATT = Chem.MolFromSmarts("[CH2]=[CH]C(=O)N")

def one(a):
    i, smi, retry = a
    out = dict(idx=i, my_msg="", my_dih=np.nan, my_planar=np.nan)
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out["my_msg"]="parse_fail"; return out
        ms = mol.GetSubstructMatches(PATT)
        if not ms:
            out["my_msg"]="no_acrylamide"; return out
        m = ms[0]
        b,a_,c,n = int(m[0]),int(m[1]),int(m[2]),int(m[4])
        mh = Chem.AddHs(mol)
        p = AllChem.ETKDGv3(); p.randomSeed = 42
        rc = AllChem.EmbedMolecule(mh, p)
        if rc != 0:
            if retry:
                p.useRandomCoords = True
                rc = AllChem.EmbedMolecule(mh, p)
            if rc != 0:
                out["my_msg"]="embed_fail"; return out
        try: AllChem.MMFFOptimizeMolecule(mh, maxIters=200)
        except Exception: pass
        d = float(GetDihedralDeg(mh.GetConformer(), b,a_,c,n))
        ad = abs(d)
        out["my_dih"]=d; out["my_planar"]=float(min(ad, abs(180.0-ad))); out["my_msg"]="ok"
    except Exception as e:
        out["my_msg"]="exc:"+type(e).__name__
    return out

if __name__=="__main__":
    coh = sys.argv[1]; retry = sys.argv[2]=="1"
    P='/Users/shaharharel/Documents/github/edit-small-mol/paper/reproducibility/metrics/planar_2d/'
    df = pd.read_csv(P+coh+'.csv')
    tasks=[(int(r.idx), str(r.smi), retry) for r in df.itertuples()]
    with ProcessPoolExecutor(max_workers=10) as ex:
        res=list(ex.map(one, tasks, chunksize=40))
    out=pd.DataFrame(res).sort_values('idx')
    out.to_csv(f'/tmp/qa2/mine_{coh}_retry{int(retry)}.csv', index=False)
    print(coh,'done', len(out))
