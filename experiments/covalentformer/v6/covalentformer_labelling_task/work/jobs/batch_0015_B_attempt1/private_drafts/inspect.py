import json,re
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdFMCS,rdMolDescriptors
ids=json.loads(Path('pair_ids.json').read_text()); out={}
for pid in ids:
 t=Path('packets/'+pid+'.txt').read_text(); a=re.search(r'input SMILES: (.+)',t)[1]; b=re.search(r'analogue SMILES: (.+)',t)[1]
 ma,mb=Chem.MolFromSmiles(a),Chem.MolFromSmiles(b)
 m=rdFMCS.FindMCS([ma,mb],timeout=1,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact)
 q=Chem.MolFromSmarts(m.smartsString); aa=ma.GetSubstructMatch(q); bb=mb.GetSubstructMatch(q)
 def info(x):return {'formula':rdMolDescriptors.CalcMolFormula(x),'rings':[len(r) for r in x.GetRingInfo().AtomRings()],'stereo':Chem.FindMolChiralCenters(x,includeUnassigned=True)}
 out[pid]={'A':info(ma),'B':info(mb),'MCS':m.numAtoms,'timeout':m.canceled,'A_outside':(Chem.MolFragmentToSmiles(ma,[i for i in range(ma.GetNumAtoms()) if i not in aa]) if len(aa)<ma.GetNumAtoms() else ''),'B_outside':(Chem.MolFragmentToSmiles(mb,[i for i in range(mb.GetNumAtoms()) if i not in bb]) if len(bb)<mb.GetNumAtoms() else '')}
Path('private_drafts/graphs.json').write_text(json.dumps(out,indent=2))
print(json.dumps(dict(list(out.items())[:5]),indent=2))
