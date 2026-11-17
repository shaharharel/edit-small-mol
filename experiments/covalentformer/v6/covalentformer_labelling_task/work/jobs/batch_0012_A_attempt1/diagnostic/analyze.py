import re,json
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdFMCS,rdMolDescriptors
ids=json.load(open('pair_ids.json'))
all={}
for pid in ids:
 t=Path('packets/'+pid+'.txt').read_text(); a=re.search(r'input SMILES: (.+)',t)[1]; b=re.search(r'analogue SMILES: (.+)',t)[1]; ma=Chem.MolFromSmiles(a); mb=Chem.MolFromSmiles(b)
 mcs=rdFMCS.FindMCS([ma,mb],timeout=3,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact)
 q=Chem.MolFromSmarts(mcs.smartsString); ia=ma.GetSubstructMatch(q); ib=mb.GetSubstructMatch(q)
 def frag(m,ix):
  rest=set(range(m.GetNumAtoms()))-set(ix)
  return Chem.MolFragmentToSmiles(m,sorted(rest)) if rest else '-'
 d={'a':a,'b':b,'formula':[rdMolDescriptors.CalcMolFormula(m) for m in [ma,mb]],'rings':[list(map(len,m.GetRingInfo().AtomRings())) for m in [ma,mb]],'stereo':[Chem.FindMolChiralCenters(m,includeUnassigned=True) for m in [ma,mb]],'mcs':mcs.numAtoms,'unmatched':[frag(ma,ia),frag(mb,ib)]}
 all[pid]=d
Path('diagnostic/graphs.json').write_text(json.dumps(all,indent=2))
for pid in ids:
 print(pid,json.dumps(all[pid]))
