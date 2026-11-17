import json
from rdkit import Chem
from rdkit.Chem import rdFMCS
p='diagnostics/graph_diff.json';d=json.load(open(p))
for k,v in d.items():
 if not v['mcs_cancelled']:continue
 ms=[Chem.MolFromSmiles(s) for s in v['smiles']]
 r=rdFMCS.FindMCS(ms,timeout=8,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact)
 print(k,r.numAtoms,r.canceled,flush=True)
 v['mcs_atoms']=r.numAtoms;v['mcs_cancelled']=r.canceled
json.dump(d,open(p,'w'),indent=2)
