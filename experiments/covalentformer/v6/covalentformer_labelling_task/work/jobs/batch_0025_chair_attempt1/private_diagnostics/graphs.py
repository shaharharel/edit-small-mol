import re,json,pathlib
from rdkit import Chem
from rdkit.Chem import rdFMCS,rdMolDescriptors
out={}
for p in sorted(pathlib.Path('packets').glob('*.txt')):
 t=p.read_text(); ss=[re.search(x+r' SMILES: (.+)',t).group(1) for x in ['input','analogue']]; ms=[Chem.MolFromSmiles(s) for s in ss]
 r=rdFMCS.FindMCS(ms,timeout=2,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact)
 q=Chem.MolFromSmarts(r.smartsString); matches=[m.GetSubstructMatch(q) for m in ms]
 out[p.stem]={'smiles':ss,'formula':[rdMolDescriptors.CalcMolFormula(m) for m in ms],'rings':[[list(r) for r in m.GetRingInfo().AtomRings()] for m in ms],'stereo':[Chem.FindMolChiralCenters(m,includeUnassigned=True) for m in ms],'mcs_atoms':r.numAtoms,'mcs_bonds':r.numBonds,'timeout':r.canceled,'unmatched':[[[a.GetIdx(),a.GetSymbol()] for a in m.GetAtoms() if a.GetIdx() not in match] for m,match in zip(ms,matches)],'canonical':[Chem.MolToSmiles(m) for m in ms]}
pathlib.Path('private_diagnostics/graphs.json').write_text(json.dumps(out,indent=2))
print('RDKit graph/MCS, formula, rings and stereo compared for',len(out),'pairs')
