import json,re,pathlib
from rdkit import Chem
from rdkit.Chem import rdFMCS,rdMolDescriptors
ids=json.load(open('pair_ids.json')); out={}
for pid in ids:
 t=pathlib.Path('packets/'+pid+'.txt').read_text(); a=re.search(r'input SMILES: (.*)',t)[1]; b=re.search(r'analogue SMILES: (.*)',t)[1]
 x,y=Chem.MolFromSmiles(a),Chem.MolFromSmiles(b)
 m=rdFMCS.FindMCS([x,y],timeout=3,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact)
 q=Chem.MolFromSmarts(m.smartsString); ax=x.GetSubstructMatch(q); by=y.GetSubstructMatch(q)
 def frag(z,keep): return Chem.MolFragmentToSmiles(z,atomsToUse=[i for i in range(z.GetNumAtoms()) if i not in keep],canonical=True) if len(keep)<z.GetNumAtoms() else '-'
 out[pid]={'a':a,'b':b,'formula':[rdMolDescriptors.CalcMolFormula(z) for z in (x,y)],'rings':[[len(r) for r in z.GetRingInfo().AtomRings()] for z in (x,y)],'stereo':[Chem.FindMolChiralCenters(z,includeUnassigned=True) for z in (x,y)],'mcs_atoms':m.numAtoms,'mcs_timeout':m.canceled,'a_residual':frag(x,ax),'b_residual':frag(y,by)}
pathlib.Path('diagnostics.json').write_text(json.dumps(out,indent=2))
