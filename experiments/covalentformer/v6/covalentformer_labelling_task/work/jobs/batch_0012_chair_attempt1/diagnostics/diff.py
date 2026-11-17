import json,re
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdFMCS,rdMolDescriptors
ids=json.load(open('pair_ids.json')); out={}
for k in ids:
 t=Path('packets/'+k+'.txt').read_text(); ss=[re.search(p,t).group(1) for p in [r'input SMILES: (.+)',r'analogue SMILES: (.+)']]; ms=[Chem.MolFromSmiles(s) for s in ss]
 r=rdFMCS.FindMCS(ms,timeout=2,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact)
 q=Chem.MolFromSmarts(r.smartsString); matches=[m.GetSubstructMatch(q) for m in ms]
 d={'smiles':ss,'formula':[rdMolDescriptors.CalcMolFormula(m) for m in ms],'rings':[[len(x) for x in m.GetRingInfo().AtomRings()] for m in ms],'stereo':[Chem.FindMolChiralCenters(m,includeUnassigned=True) for m in ms],'mcs_atoms':r.numAtoms,'mcs_cancelled':r.canceled,'outside_mcs':[Chem.MolFragmentToSmiles(m,[a.GetIdx() for a in m.GetAtoms() if a.GetIdx() not in match]) if len(match)<m.GetNumAtoms() else '' for m,match in zip(ms,matches)]}; out[k]=d
json.dump(out,open('diagnostics/graph_diff.json','w'),indent=2)
for k,d in out.items(): print(k,d['formula'],d['rings'],d['stereo'],'MCS',d['mcs_atoms'],d['outside_mcs'])
