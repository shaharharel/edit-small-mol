import json,re
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors,rdFMCS
out={}
for pid in json.load(open('pair_ids.json')):
 t=Path('packets',pid+'.txt').read_text(); a=re.search(r'input SMILES: (.+)',t)[1]; b=re.search(r'analogue SMILES: (.+)',t)[1]
 ms=[Chem.MolFromSmiles(s) for s in (a,b)]
 info=[]
 for m in ms:
  info.append(dict(formula=rdMolDescriptors.CalcMolFormula(m),rings=[len(r) for r in m.GetRingInfo().AtomRings()],stereo=Chem.FindMolChiralCenters(m,includeUnassigned=True),canonical=Chem.MolToSmiles(m)))
 r=rdFMCS.FindMCS(ms,timeout=3,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact)
 q=Chem.MolFromSmarts(r.smartsString)
 fragments=[]
 for m in ms:
  match=m.GetSubstructMatch(q)
  ids=[i for i in range(m.GetNumAtoms()) if i not in match]; fragments.append(Chem.MolFragmentToSmiles(m,atomsToUse=ids) if ids else "")
 out[pid]=dict(a=a,b=b,info=info,mcs_atoms=r.numAtoms,mcs_bonds=r.numBonds,mcs_cancelled=r.canceled,unmatched=fragments)
Path('diagnostic/graphs.json').write_text(json.dumps(out,indent=2))
