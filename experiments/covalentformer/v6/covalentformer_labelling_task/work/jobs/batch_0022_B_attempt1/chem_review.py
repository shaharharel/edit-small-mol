import json,re
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdFMCS,rdMolDescriptors
ids=json.load(open('pair_ids.json'))
def load(pid):
 t=Path('packets/'+pid+'.txt').read_text(); a=re.search(r'input SMILES: (.+)',t)[1]; b=re.search(r'analogue SMILES: (.+)',t)[1];return t,a,b
if __name__=='__main__':
 import sys
 for pid in ids[int(sys.argv[1]):int(sys.argv[2])]:
  t,a,b=load(pid); ma,mb=Chem.MolFromSmiles(a),Chem.MolFromSmiles(b)
  m=rdFMCS.FindMCS([ma,mb],timeout=3,ringMatchesRingOnly=True,completeRingsOnly=True,bondCompare=rdFMCS.BondCompare.CompareOrderExact)
  qa=Chem.MolFromSmarts(m.smartsString); aa=ma.GetSubstructMatch(qa);bb=mb.GetSubstructMatch(qa)
  def extra(mol,match):return Chem.MolFragmentToSmiles(mol,atomsToUse=[i for i in range(mol.GetNumAtoms()) if i not in match]) if len(match)<mol.GetNumAtoms() else '-'
  print(pid, 'FORMULA',rdMolDescriptors.CalcMolFormula(ma),'->',rdMolDescriptors.CalcMolFormula(mb),'RINGS', [len(x) for x in ma.GetRingInfo().AtomRings()],'->',[len(x) for x in mb.GetRingInfo().AtomRings()],'STEREO',Chem.FindMolChiralCenters(ma,includeUnassigned=True),'->',Chem.FindMolChiralCenters(mb,includeUnassigned=True),'MCS',m.numAtoms,'Aonly',extra(ma,aa),'Bonly',extra(mb,bb))
