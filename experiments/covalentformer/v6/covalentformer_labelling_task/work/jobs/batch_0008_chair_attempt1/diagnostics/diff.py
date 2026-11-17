import json,re
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdFMCS,rdMolDescriptors
out={}
for pid in json.load(open('pair_ids.json')):
 t=Path('packets/'+pid+'.txt').read_text(); ss=[re.search(k+r' SMILES: (.+)',t).group(1) for k in ['input','analogue']]; a,b=map(Chem.MolFromSmiles,ss)
 m=rdFMCS.FindMCS([a,b],timeout=2,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact)
 q=Chem.MolFromSmarts(m.smartsString); ma=a.GetSubstructMatch(q); mb=b.GetSubstructMatch(q)
 def rem(m,ids): return Chem.MolFragmentToSmiles(m,atomsToUse=[i for i in range(m.GetNumAtoms()) if i not in ids]) if len(ids)<m.GetNumAtoms() else '-'
 d={'smiles':ss,'formula':[rdMolDescriptors.CalcMolFormula(x) for x in [a,b]],'rings':[[len(z) for z in x.GetRingInfo().AtomRings()] for x in [a,b]],'stereo':[Chem.FindMolChiralCenters(x,includeUnassigned=True) for x in [a,b]],'mcs_atoms':m.numAtoms,'removed':rem(a,ma),'added':rem(b,mb),'mcs':m.smartsString,'matches':[ma,mb]};out[pid]=d
 print(pid,*d['formula'],'rings',d['rings'],'stereo',d['stereo'],'delta',d['removed'],'>>',d['added'])
Path('diagnostics/diffs.json').write_text(json.dumps(out,indent=2))
