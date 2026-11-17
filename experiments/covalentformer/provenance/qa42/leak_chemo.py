import sys, json, itertools
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog('rdApp.*')
CF='/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer'
out={}

d = pd.read_csv(f'{CF}/data/steer_k8/steer_pairs.csv')
tr = d[d.split=='train']; va = d[d.split=='valid']
print('rows', len(d), 'train', len(tr), 'valid', len(va))

_cc={}
def canon(s):
    if s in _cc: return _cc[s]
    m=Chem.MolFromSmiles(s); r=Chem.MolToSmiles(m) if m else None
    _cc[s]=r; return r

# ---------------- 2.2 LEAKAGE ----------------
for col in ('parent','variant'):
    raw=set(d[col]); can={canon(x) for x in raw}-{None}
    out[f'noncanonical_frac_{col}'] = float(np.mean([canon(x)!=x for x in d[col] if canon(x)]))
    out[f'n_unique_raw_{col}']=len(raw); out[f'n_unique_canon_{col}']=len(can)

def sets(df):
    p_raw=set(df.parent); v_raw=set(df.variant)
    p_c={canon(x) for x in p_raw}-{None}; v_c={canon(x) for x in v_raw}-{None}
    return p_raw,v_raw,p_c,v_c
tp_raw,tv_raw,tp_c,tv_c = sets(tr)
vp_raw,vv_raw,vp_c,vv_c = sets(va)

out['disjoint_RAW'] = dict(
    parent_parent=len(tp_raw & vp_raw), variant_variant=len(tv_raw & vv_raw),
    parent_variant=len(tp_raw & vv_raw), variant_parent=len(tv_raw & vp_raw),
    anyrole_anyrole=len((tp_raw|tv_raw) & (vp_raw|vv_raw)))
out['disjoint_CANON'] = dict(
    parent_parent=len(tp_c & vp_c), variant_variant=len(tv_c & vv_c),
    parent_variant=len(tp_c & vv_c), variant_parent=len(tv_c & vp_c),
    anyrole_anyrole=len((tp_c|tv_c) & (vp_c|vv_c)))
# rows affected
tr_any_c = tp_c|tv_c
va_rows_leaking = va.apply(lambda r: (canon(r.parent) in tr_any_c) or (canon(r.variant) in tr_any_c), axis=1)
out['valid_rows_with_ANY_canon_molecule_in_train'] = int(va_rows_leaking.sum())
out['valid_rows_frac'] = float(va_rows_leaking.mean())

# nearest-train-neighbour Tanimoto DISTRIBUTION over valid molecules
gen=AllChem.GetMorganGenerator(radius=2,fpSize=2048)
def fp(s):
    m=Chem.MolFromSmiles(s); return gen.GetFingerprint(m) if m else None
tr_mols=sorted(tr_any_c)
tr_fps=[f for f in (fp(s) for s in tr_mols) if f is not None]
va_mols=sorted((vp_c|vv_c)-{None})
nn=[]
for s in va_mols:
    f=fp(s)
    if f is None: continue
    nn.append(max(DataStructs.BulkTanimotoSimilarity(f,tr_fps)))
nn=np.array(nn)
out['nn_tanimoto'] = dict(n=int(len(nn)), mean=float(nn.mean()), median=float(np.median(nn)),
    p5=float(np.percentile(nn,5)), p25=float(np.percentile(nn,25)), p75=float(np.percentile(nn,75)),
    p95=float(np.percentile(nn,95)), max=float(nn.max()), min=float(nn.min()),
    frac_ge_0p4=float((nn>=0.4).mean()), frac_ge_0p6=float((nn>=0.6).mean()),
    frac_ge_0p8=float((nn>=0.8).mean()), frac_eq_1=float((nn>=0.999).mean()))

# scaffold disjointness (stamp claims 0.189 / 0.338)
def murcko(s):
    m=Chem.MolFromSmiles(s)
    if m is None: return None
    try: return MurckoScaffold.MurckoScaffoldSmiles(mol=m)
    except Exception: return None
tr_scaf = {murcko(s) for s in tr_any_c} - {None}
out['valid_rows_parent_scaffold_in_train'] = float(va.parent.map(lambda s: murcko(s) in tr_scaf).mean())
out['valid_rows_variant_scaffold_in_train'] = float(va.variant.map(lambda s: murcko(s) in tr_scaf).mean())

# _comp partition check
out['comp'] = dict(n_comp_all=int(d._comp.nunique()), n_comp_valid=int(va._comp.nunique()),
                   n_comp_train=int(tr._comp.nunique()),
                   comps_straddling_split=int(len(set(tr._comp)&set(va._comp))))

json.dump(out, open('/tmp/qa2/leak.json','w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
