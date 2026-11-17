import re,json
from rdkit import Chem
from rdkit.Chem import rdFMCS,rdMolDescriptors
out={}
for p in json.load(open('pair_ids.json')):
 t=open('packets/'+p+'.txt').read(); a,b=[re.search(x+r' SMILES: (.+)',t).group(1) for x in ['input','analogue']]; ms=[Chem.MolFromSmiles(s) for s in [a,b]]
 m=rdFMCS.FindMCS(ms,timeout=3,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact)
 q=Chem.MolFromSmarts(m.smartsString); matches=[x.GetSubstructMatch(q) for x in ms]
 d={'smiles':[a,b],'formula':[rdMolDescriptors.CalcMolFormula(x) for x in ms],'rings':[[list(r) for r in x.GetRingInfo().AtomRings()] for x in ms],'stereo':[Chem.FindMolChiralCenters(x,includeUnassigned=True) for x in ms],'mcs_atoms':m.numAtoms,'unmatched':[Chem.MolFragmentToSmiles(x,atomsToUse=[i for i in range(x.GetNumAtoms()) if i not in match]) if len(match)<x.GetNumAtoms() else '' for x,match in zip(ms,matches)]}
 out[p]=d
 print(p,d['formula'],'rings',[[len(r) for r in rs] for rs in d['rings']],'stereo',d['stereo'],'MCS',m.numAtoms,'delta',d['unmatched'])
json.dump(out,open('diagnostic/diffs.json','w'),indent=2)
