from rdkit import Chem
from rdkit.Chem import rdFMCS,rdMolDescriptors
import json,re
ids=json.load(open('pair_ids.json')); out={}
for p in ids:
 t=open('packets/'+p+'.txt').read(); a=re.search(r'input SMILES: (.+)',t)[1]; b=re.search(r'analogue SMILES: (.+)',t)[1]; x,y=map(Chem.MolFromSmiles,(a,b)); m=rdFMCS.FindMCS([x,y],timeout=2,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact)
 q=Chem.MolFromSmarts(m.smartsString); ax=x.GetSubstructMatch(q); by=y.GetSubstructMatch(q)
 def frag(z,keep):
  ix=[i for i in range(z.GetNumAtoms()) if i not in keep]; return Chem.MolFragmentToSmiles(z,atomsToUse=ix) if ix else ''
 out[p]={'A':a,'B':b,'formula':[rdMolDescriptors.CalcMolFormula(z) for z in (x,y)],'rings':[list(map(len,z.GetRingInfo().AtomRings())) for z in (x,y)],'stereo':[Chem.FindMolChiralCenters(z,includeUnassigned=True) for z in (x,y)],'mcs':m.numAtoms,'removed':frag(x,ax),'added':frag(y,by)}
json.dump(out,open('graph_diffs.json','w'),indent=2)
print('RDKit computed',len(out))
