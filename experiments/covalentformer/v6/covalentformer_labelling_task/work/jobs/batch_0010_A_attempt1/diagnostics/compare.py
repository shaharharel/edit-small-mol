import json,re,pathlib
from rdkit import Chem
from rdkit.Chem import rdFMCS,rdMolDescriptors
ids=json.load(open('pair_ids.json')); out={}
for p in ids:
 t=pathlib.Path('packets/'+p+'.txt').read_text(); a=re.search(r'input SMILES: (.+)',t)[1]; b=re.search(r'analogue SMILES: (.+)',t)[1]
 ma,mb=Chem.MolFromSmiles(a),Chem.MolFromSmiles(b)
 m=rdFMCS.FindMCS([ma,mb],timeout=2,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact)
 q=Chem.MolFromSmarts(m.smartsString); aa=ma.GetSubstructMatch(q); bb=mb.GetSubstructMatch(q)
 out[p]={'a':a,'b':b,'formula':[rdMolDescriptors.CalcMolFormula(x) for x in [ma,mb]],'rings':[list(map(len,x.GetRingInfo().AtomRings())) for x in [ma,mb]],'stereo':[Chem.FindMolChiralCenters(x,includeUnassigned=True) for x in [ma,mb]],'mcs_atoms':m.numAtoms,'a_unmatched':Chem.MolFragmentToSmiles(ma,[i for i in range(ma.GetNumAtoms()) if i not in aa]) if len(aa)<ma.GetNumAtoms() else "",'b_unmatched':Chem.MolFragmentToSmiles(mb,[i for i in range(mb.GetNumAtoms()) if i not in bb]) if len(bb)<mb.GetNumAtoms() else ""}
pathlib.Path('diagnostics/graphs.json').write_text(json.dumps(out,indent=2))
