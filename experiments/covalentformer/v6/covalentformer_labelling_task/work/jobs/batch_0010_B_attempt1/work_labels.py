import json,re,pathlib
from rdkit import Chem
from rdkit.Chem import rdFMCS,rdMolDescriptors
ids=json.load(open('pair_ids.json'))
def packet(p): return pathlib.Path('packets',p+'.txt').read_text()
def mols(p):
 t=packet(p); return [re.search(x+r' SMILES: (.+)',t)[1] for x in ['input','analogue']]
def frag(m,match):
 ids=[i for i in range(m.GetNumAtoms()) if i not in match]
 return Chem.MolFragmentToSmiles(m,atomsToUse=ids) if ids else ""
def diag(p):
 a,b=map(Chem.MolFromSmiles,mols(p)); m=rdFMCS.FindMCS([a,b],timeout=2,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact)
 q=Chem.MolFromSmarts(m.smartsString); ma=a.GetSubstructMatch(q);mb=b.GetSubstructMatch(q)
 return dict(formula=[rdMolDescriptors.CalcMolFormula(x) for x in [a,b]],rings=[[len(r) for r in x.GetRingInfo().AtomRings()] for x in [a,b]],stereo=[Chem.FindMolChiralCenters(x,includeUnassigned=True) for x in [a,b]],mcs=m.numAtoms,removed=frag(a,ma),added=frag(b,mb))
if __name__=='__main__':
 import sys
 for p in ids[int(sys.argv[1]):int(sys.argv[2])]: print(p,json.dumps(diag(p)))
