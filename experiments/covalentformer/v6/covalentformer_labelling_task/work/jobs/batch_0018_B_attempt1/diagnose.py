import json,re
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdFMCS,rdMolDescriptors
out={}
for pid in json.load(open('pair_ids.json')):
 t=Path('packets/'+pid+'.txt').read_text(); sa=re.search(r'input SMILES: (.*)',t)[1]; sb=re.search(r'analogue SMILES: (.*)',t)[1]
 a,b=map(Chem.MolFromSmiles,(sa,sb)); m=rdFMCS.FindMCS([a,b],timeout=2,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact)
 q=Chem.MolFromSmarts(m.smartsString); ma=a.GetSubstructMatch(q); mb=b.GetSubstructMatch(q)
 def desc(x):return {'formula':rdMolDescriptors.CalcMolFormula(x),'rings':[len(r) for r in x.GetRingInfo().AtomRings()],'stereo':Chem.FindMolChiralCenters(x,includeUnassigned=True)}
 def frag(x,match):return Chem.MolFragmentToSmiles(x,atomsToUse=[i for i in range(x.GetNumAtoms()) if i not in match]) if len(match)<x.GetNumAtoms() else ''
 out[pid]={'A':desc(a),'B':desc(b),'MCS':m.numAtoms,'A_out':frag(a,ma),'B_out':frag(b,mb),'timeout':m.canceled}
Path('diagnostics.json').write_text(json.dumps(out,indent=2))
