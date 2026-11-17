import json,re,pathlib
from rdkit import Chem
from rdkit.Chem import rdFMCS,rdMolDescriptors
out={}
for pid in json.load(open('pair_ids.json')):
 t=pathlib.Path('packets/'+pid+'.txt').read_text(); ss=[re.search(x+r' SMILES: (.+)',t).group(1) for x in ['input','analogue']]; ms=list(map(Chem.MolFromSmiles,ss))
 mcs=rdFMCS.FindMCS(ms,timeout=2,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact)
 q=Chem.MolFromSmarts(mcs.smartsString); matches=[m.GetSubstructMatch(q) for m in ms]
 d={'formula':[rdMolDescriptors.CalcMolFormula(m) for m in ms], 'rings':[[len(r) for r in m.GetRingInfo().AtomRings()] for m in ms], 'stereo':[Chem.FindMolChiralCenters(m,includeUnassigned=True) for m in ms], 'MCS':mcs.numAtoms,'unmatched':[(Chem.MolFragmentToSmiles(m,atomsToUse=[a.GetIdx() for a in m.GetAtoms() if a.GetIdx() not in match]) if len(match)<m.GetNumAtoms() else "") for m,match in zip(ms,matches)]}
 out[pid]=d
 print(pid,json.dumps(d))
json.dump(out,open('diagnostic/graphs.json','w'),indent=2)
