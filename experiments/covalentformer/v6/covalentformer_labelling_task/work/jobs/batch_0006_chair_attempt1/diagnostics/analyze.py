import json,re,pathlib
from rdkit import Chem
from rdkit.Chem import rdFMCS,rdMolDescriptors
out={}
for p in sorted(pathlib.Path('packets').glob('*.txt')):
 t=p.read_text(); ss=[re.search(r'^'+k+r' SMILES: (.+)$',t,re.M).group(1) for k in ['input','analogue']]; ms=[Chem.MolFromSmiles(s) for s in ss]
 mcs=rdFMCS.FindMCS(ms,timeout=3,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact,atomCompare=rdFMCS.AtomCompare.CompareElements)
 d={'formula':[rdMolDescriptors.CalcMolFormula(m) for m in ms],'rings':[[list(r) for r in m.GetRingInfo().AtomRings()] for m in ms],'stereo':[Chem.FindMolChiralCenters(m,includeUnassigned=True) for m in ms],'mcs_atoms':mcs.numAtoms,'mcs_bonds':mcs.numBonds,'mcs_smarts':mcs.smartsString,'timeout':mcs.canceled}
 q=Chem.MolFromSmarts(mcs.smartsString)
 d['outside_mcs']=[(Chem.MolFragmentToSmiles(m,atomsToUse=ix) if (ix:=[i for i in range(m.GetNumAtoms()) if i not in m.GetSubstructMatch(q)]) else '') for m in ms]
 out[p.stem]=d
pathlib.Path('diagnostics/rdkit.json').write_text(json.dumps(out,indent=2))
for k,d in out.items():print(k,d['formula'],'rings',[[len(r) for r in rs] for rs in d['rings']],'stereo',d['stereo'],'MCS',d['mcs_atoms'],d['outside_mcs'], 'timeout',d['timeout'])
