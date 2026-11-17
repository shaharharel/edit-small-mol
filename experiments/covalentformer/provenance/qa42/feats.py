import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, GraphDescriptors, rdMolDescriptors as rdmd, AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog('rdApp.*')

def topo_diameter(m):
    d = Chem.GetDistanceMatrix(m)
    return float(d.max())

def topo_radius(m):
    d = Chem.GetDistanceMatrix(m)
    return float(d.max(axis=1).min())

def desc(smi):
    m = Chem.MolFromSmiles(smi)
    d = Chem.GetDistanceMatrix(m)
    ri = m.GetRingInfo()
    nar = ri.NumRings()
    # fused-ring atoms: atoms in >1 ring
    fused = sum(1 for a in m.GetAtoms() if ri.NumAtomRings(a.GetIdx())>1)
    branch = sum(1 for a in m.GetAtoms() if a.GetDegree()>=3)
    branch4 = sum(1 for a in m.GetAtoms() if a.GetDegree()>=4)
    # path counts
    pc = {f'pathN{n}': float(len(Chem.FindAllPathsOfLengthN(m,n,useBonds=True))) for n in (2,3,4,5,6,7)}
    nheavy = m.GetNumHeavyAtoms()
    wiener = float(d.sum()/2.0)
    ecc = d.max(axis=1)
    out = dict(
        diam=topo_diameter(m), radius=topo_radius(m),
        heavy=float(nheavy), mw=Descriptors.MolWt(m),
        rotb=float(rdmd.CalcNumRotatableBonds(m)),
        rings=float(nar), arom_rings=float(rdmd.CalcNumAromaticRings(m)),
        ali_rings=float(rdmd.CalcNumAliphaticRings(m)),
        fused_atoms=float(fused), branch=float(branch), branch4=float(branch4),
        kappa1=GraphDescriptors.Kappa1(m), kappa2=GraphDescriptors.Kappa2(m),
        kappa3=GraphDescriptors.Kappa3(m),
        chi0=GraphDescriptors.Chi0(m), chi1=GraphDescriptors.Chi1(m),
        chi0n=GraphDescriptors.Chi0n(m), chi1n=GraphDescriptors.Chi1n(m),
        chi2n=GraphDescriptors.Chi2n(m), chi3n=GraphDescriptors.Chi3n(m),
        chi4n=GraphDescriptors.Chi4n(m),
        balabanJ=GraphDescriptors.BalabanJ(m), bertzCT=GraphDescriptors.BertzCT(m),
        hallkier=GraphDescriptors.HallKierAlpha(m), ipc=float(np.log1p(GraphDescriptors.Ipc(m, avg=True))),
        tpsa=rdmd.CalcTPSA(m), logp=Descriptors.MolLogP(m),
        fcsp3=rdmd.CalcFractionCSP3(m),
        nbonds=float(m.GetNumBonds()),
        wiener=wiener, wiener_norm=wiener/max(nheavy,1),
        ecc_mean=float(ecc.mean()), ecc_std=float(ecc.std()),
        # "radius of gyration proxy": sqrt(mean squared topological dist to centroid-ish)
        rg2d=float(np.sqrt((d**2).sum()/(2.0*nheavy**2))),
        spiro=float(rdmd.CalcNumSpiroAtoms(m)), bridge=float(rdmd.CalcNumBridgeheadAtoms(m)),
        amide=float(rdmd.CalcNumAmideBonds(m)),
        hbd=float(rdmd.CalcNumHBD(m)), hba=float(rdmd.CalcNumHBA(m)),
        # max ring size
        maxring=float(max([len(r) for r in ri.AtomRings()], default=0)),
        # longest chain of non-ring bonds proxy: rotb/diam
        **pc,
    )
    return out

def scaffold(smi):
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(smi=smi, includeChirality=False)
    except Exception:
        return smi

def ecfp(smi, nbits=4096, r=2):
    m = Chem.MolFromSmiles(smi)
    fp = AllChem.GetMorganFingerprintAsBitVect(m, r, nBits=nbits)
    a = np.zeros(nbits, dtype=np.int8)
    from rdkit import DataStructs
    DataStructs.ConvertToNumpyArray(fp, a)
    return a.astype(np.float32)

# --- conformer-free GEOMETRIC proxies: estimate the max interatomic distance in ANGSTROM
#     from topology alone, using idealised bond lengths and an all-trans zig-zag projection.
_BL = {(6,6,Chem.BondType.SINGLE):1.54,(6,6,Chem.BondType.DOUBLE):1.34,
       (6,6,Chem.BondType.TRIPLE):1.20,(6,6,Chem.BondType.AROMATIC):1.39,
       (6,7,Chem.BondType.SINGLE):1.47,(6,7,Chem.BondType.DOUBLE):1.28,
       (6,7,Chem.BondType.AROMATIC):1.34,(6,8,Chem.BondType.SINGLE):1.43,
       (6,8,Chem.BondType.DOUBLE):1.23,(6,8,Chem.BondType.AROMATIC):1.36,
       (7,7,Chem.BondType.SINGLE):1.45,(7,7,Chem.BondType.AROMATIC):1.35,
       (6,16,Chem.BondType.SINGLE):1.82,(6,9,Chem.BondType.SINGLE):1.35,
       (6,17,Chem.BondType.SINGLE):1.77,(7,8,Chem.BondType.SINGLE):1.40,
       (8,16,Chem.BondType.DOUBLE):1.44,(7,16,Chem.BondType.SINGLE):1.63}
def _blen(b):
    z=tuple(sorted((b.GetBeginAtom().GetAtomicNum(),b.GetEndAtom().GetAtomicNum())))
    return _BL.get((z[0],z[1],b.GetBondType()), 1.50)

def geom_proxy(smi):
    import networkx as nx
    m=Chem.MolFromSmiles(smi)
    d=Chem.GetDistanceMatrix(m)
    n=m.GetNumAtoms()
    G=nx.Graph()
    G.add_nodes_from(range(n))
    for b in m.GetBonds():
        G.add_edge(b.GetBeginAtomIdx(),b.GetEndAtomIdx(),w=_blen(b),ring=b.IsInRing())
    i,j=np.unravel_index(int(np.argmax(d)), d.shape)
    try:
        path=nx.shortest_path(G,i,j)
    except Exception:
        path=[i,j]
    Lsum=0.0; Lring=0.0; nring=0
    for a,b_ in zip(path,path[1:]):
        w=G[a][b_]['w']; Lsum+=w
        if G[a][b_]['ring']: Lring+=w; nring+=1
    nb=len(path)-1
    # all-trans zig-zag: acyclic bonds project ~sin(54.75)=0.8166 of their length onto the axis;
    # ring bonds traversed across an aromatic ring project closer to full length.
    proj = 0.8166*(Lsum-Lring) + 0.95*Lring
    # weighted graph diameter in angstrom (max over all pairs of weighted shortest path)
    return dict(pathlen_A=Lsum, proj_A=proj, path_nbonds=float(nb),
                ring_frac_on_path=(nring/nb if nb else 0.0), ring_len_on_path=Lring,
                proj_over_diam=proj/max(d.max(),1.0))
