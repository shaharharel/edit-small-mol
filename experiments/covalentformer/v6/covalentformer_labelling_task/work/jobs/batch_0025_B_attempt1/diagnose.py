import json,re
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdFMCS,rdMolDescriptors
def frag(z,m):
 a=[i for i in range(z.GetNumAtoms()) if i not in m]
 return Chem.MolFragmentToSmiles(z,a) if a else ''
ids=json.load(open('pair_ids.json')); out={}
for pid in ids:
 t=Path('packets/'+pid+'.txt').read_text(); a=re.search(r'input SMILES: (.+)',t)[1]; b=re.search(r'analogue SMILES: (.+)',t)[1]
 x,y=map(Chem.MolFromSmiles,(a,b)); m=rdFMCS.FindMCS([x,y],timeout=2,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact)
 q=Chem.MolFromSmarts(m.smartsString); mx=x.GetSubstructMatch(q); my=y.GetSubstructMatch(q)
 def info(z):return {'formula':rdMolDescriptors.CalcMolFormula(z),'rings':[len(r) for r in z.GetRingInfo().AtomRings()],'stereo':Chem.FindMolChiralCenters(z,includeUnassigned=True)}
 out[pid]={'a':a,'b':b,'A':info(x),'B':info(y),'mcs':m.numAtoms,'timeout':m.canceled,'removed':frag(x,mx),'added':frag(y,my)}
Path('diagnostics.json').write_text(json.dumps(out,indent=2))
