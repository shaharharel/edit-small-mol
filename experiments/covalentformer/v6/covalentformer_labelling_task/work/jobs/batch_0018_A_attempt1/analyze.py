import json,re,pathlib
from rdkit import Chem
from rdkit.Chem import rdFMCS,rdMolDescriptors
ids=json.load(open('pair_ids.json'))
D={}
for p in ids:
 t=pathlib.Path('packets/'+p+'.txt').read_text(); a=re.search(r'input SMILES: (.+)',t)[1]; b=re.search(r'analogue SMILES: (.+)',t)[1]
 ms=[Chem.MolFromSmiles(s) for s in [a,b]]
 out=[]
 for m in ms:
  out.append(dict(formula=rdMolDescriptors.CalcMolFormula(m),rings=[len(r) for r in m.GetRingInfo().AtomRings()],stereo=Chem.FindMolChiralCenters(m,includeUnassigned=True)))
 mc=rdFMCS.FindMCS(ms,timeout=2,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact)
 q=Chem.MolFromSmarts(mc.smartsString); matches=[m.GetSubstructMatch(q) for m in ms]
 frags=[Chem.MolFragmentToSmiles(m,atomsToUse=[i for i in range(m.GetNumAtoms()) if i not in mt]) if len(mt)<m.GetNumAtoms() else '' for m,mt in zip(ms,matches)]
 D[p]=dict(a=a,b=b,analysis=out,mcs=mc.numAtoms,removed_added=frags)
json.dump(D,open('molecule_diffs.json','w'),indent=2)
