import json,re
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdFMCS,rdMolDescriptors
ids=json.loads(Path('pair_ids.json').read_text()); out={}
for pid in ids:
 t=Path('packets',pid+'.txt').read_text(); a=re.search(r'input SMILES: (.+)',t)[1]; b=re.search(r'analogue SMILES: (.+)',t)[1]; ms=[Chem.MolFromSmiles(x) for x in (a,b)]
 r=rdFMCS.FindMCS(ms,timeout=2,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact)
 q=Chem.MolFromSmarts(r.smartsString); matches=[m.GetSubstructMatch(q) for m in ms]
 d={'a':a,'b':b,'formula':[rdMolDescriptors.CalcMolFormula(m) for m in ms],'rings':[[len(x) for x in m.GetRingInfo().AtomRings()] for m in ms],'stereo':[Chem.FindMolChiralCenters(m,includeUnassigned=True) for m in ms],'mcs_atoms':r.numAtoms,'mcs_timeout':r.canceled,'unmatched':[Chem.MolFragmentToSmiles(m,atomsToUse=[i for i in range(m.GetNumAtoms()) if i not in ma]) if len(ma)<m.GetNumAtoms() else '' for m,ma in zip(ms,matches)]}
 out[pid]=d
Path('diagnostics/graphs.json').write_text(json.dumps(out,indent=2))
for pid in ids[:10]: print(pid,json.dumps(out[pid]))
