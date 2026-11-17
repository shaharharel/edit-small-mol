import json,re,pathlib
from rdkit import Chem
from rdkit.Chem import rdFMCS,rdMolDescriptors
out={}
for pid in json.load(open('pair_ids.json')):
 t=pathlib.Path('packets',pid+'.txt').read_text(); sa=re.search(r'input SMILES: (.*)',t)[1]; sb=re.search(r'analogue SMILES: (.*)',t)[1]
 a,b=map(Chem.MolFromSmiles,(sa,sb))
 m=rdFMCS.FindMCS([a,b],timeout=3,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact,matchValences=True)
 q=Chem.MolFromSmarts(m.smartsString); ma=a.GetSubstructMatch(q); mb=b.GetSubstructMatch(q)
 def info(x): return dict(formula=rdMolDescriptors.CalcMolFormula(x),rings=[len(r) for r in x.GetRingInfo().AtomRings()],stereo=Chem.FindMolChiralCenters(x,includeUnassigned=True))
 def frag(x,keep):
  ids=[i for i in range(x.GetNumAtoms()) if i not in keep]
  return Chem.MolFragmentToSmiles(x,atomsToUse=ids) if ids else ''
 out[pid]=dict(A=info(a),B=info(b),mcs_atoms=m.numAtoms,mcs_cancelled=m.canceled,removed=frag(a,ma),added=frag(b,mb))
json.dump(out,open('private_diagnostics/graph_diff.json','w'),indent=2)
for p,v in out.items(): print(p,json.dumps(v,separators=(',',':')))
