import json,re
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdFMCS,rdMolDescriptors
def frag(m,ids): return Chem.MolFragmentToSmiles(m,atomsToUse=ids) if ids else ""
ids=json.load(open('pair_ids.json')); data={}
for pid in ids:
 t=Path('packets/'+pid+'.txt').read_text(); a=re.search(r'input SMILES: (.+)',t)[1]; b=re.search(r'analogue SMILES: (.+)',t)[1]; ma=Chem.MolFromSmiles(a);mb=Chem.MolFromSmiles(b)
 mcs=rdFMCS.FindMCS([ma,mb],timeout=3,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact,matchChiralTag=True); q=Chem.MolFromSmarts(mcs.smartsString); ia=ma.GetSubstructMatch(q);ib=mb.GetSubstructMatch(q)
 info=dict(a=a,b=b,formula=[rdMolDescriptors.CalcMolFormula(x) for x in (ma,mb)],rings=[list(map(len,x.GetRingInfo().AtomRings())) for x in (ma,mb)],stereo=[Chem.FindMolChiralCenters(x,includeUnassigned=True) for x in (ma,mb)],mcs_atoms=mcs.numAtoms,timeout=mcs.canceled,removed=frag(ma,[i for i in range(ma.GetNumAtoms()) if i not in ia]),added=frag(mb,[i for i in range(mb.GetNumAtoms()) if i not in ib]))
 data[pid]=info
Path('diagnostics/graphs.json').write_text(json.dumps(data,indent=2))
