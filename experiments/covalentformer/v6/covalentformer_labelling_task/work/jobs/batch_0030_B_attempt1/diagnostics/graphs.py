import json,re
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdFMCS,rdMolDescriptors
ids=json.load(open('pair_ids.json')); out={}
for p in ids:
 t=Path('packets/'+p+'.txt').read_text(); a=re.search(r'input SMILES: (.+)',t)[1]; b=re.search(r'analogue SMILES: (.+)',t)[1]; ma,mb=map(Chem.MolFromSmiles,(a,b))
 m=rdFMCS.FindMCS([ma,mb],timeout=3,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact)
 q=Chem.MolFromSmarts(m.smartsString); aa=ma.GetSubstructMatch(q); bb=mb.GetSubstructMatch(q)
 def desc(x):return {'formula':rdMolDescriptors.CalcMolFormula(x),'rings':[len(r) for r in x.GetRingInfo().AtomRings()],'stereo':Chem.FindMolChiralCenters(x,includeUnassigned=True)}
 def rem(x,match):return Chem.MolFragmentToSmiles(x,atomsToUse=[i for i in range(x.GetNumAtoms()) if i not in match]) if len(match)<x.GetNumAtoms() else ''
 out[p]={'A':desc(ma),'B':desc(mb),'MCS_atoms':m.numAtoms,'MCS_timeout':m.canceled,'A_unmatched':rem(ma,aa),'B_unmatched':rem(mb,bb)}
Path('diagnostics/graphs.json').write_text(json.dumps(out,indent=2))
