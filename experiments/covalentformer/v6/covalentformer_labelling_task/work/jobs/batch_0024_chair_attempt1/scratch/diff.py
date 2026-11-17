import json,re
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdFMCS,rdMolDescriptors
out={}
for p in json.load(open('pair_ids.json')):
 t=Path('packets/'+p+'.txt').read_text(); a=re.search(r'input SMILES: (.+)',t)[1]; b=re.search(r'analogue SMILES: (.+)',t)[1]
 x,y=map(Chem.MolFromSmiles,(a,b)); m=rdFMCS.FindMCS([x,y],timeout=2,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact)
 q=Chem.MolFromSmarts(m.smartsString); u=x.GetSubstructMatch(q);v=y.GetSubstructMatch(q)
 d={'A_formula':rdMolDescriptors.CalcMolFormula(x),'B_formula':rdMolDescriptors.CalcMolFormula(y),'rings':[list(map(len,z.GetRingInfo().AtomRings())) for z in (x,y)],'stereo':[Chem.FindMolChiralCenters(z,includeUnassigned=True) for z in (x,y)],'MCS_atoms':m.numAtoms,'timeout':m.canceled,'A_outside_MCS':Chem.MolFragmentToSmiles(x,[i for i in range(x.GetNumAtoms()) if i not in u]) if len(u)<x.GetNumAtoms() else "",'B_outside_MCS':Chem.MolFragmentToSmiles(y,[i for i in range(y.GetNumAtoms()) if i not in v]) if len(v)<y.GetNumAtoms() else ""}
 out[p]=d
 print(p,json.dumps(d))
Path('scratch/graph_audit.json').write_text(json.dumps(out,indent=2))
