import json,re
from pathlib import Path
D=Path('draft.json')
d=json.loads(D.read_text()) if D.exists() else {}
def add(n,group,kind,target,reason,atom,partner,dist,fate,notes='',conflict=False):
 p=f'P{n:06d}'; t=Path('packets/'+p+'.txt').read_text();d[p]={'pair_id':p,'analogue_smiles':re.search(r'analogue SMILES: (.+)',t)[1],'reasoning':reason,'changed_group':group,'intent_source':'inferred' if kind else 'none','intent_kind':kind,'intent_target':target,'contacts_cited':[{'ligand_atom':atom,'partner':partner,'distance_A':dist,'fate':fate}] if atom else [],'direction_conflict':conflict,'notes':notes}
def save():D.write_text(json.dumps(d,indent=2))
