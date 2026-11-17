import json,re,sys
from pathlib import Path
p=Path('private_drafts/labels.json'); d=json.loads(p.read_text()) if p.exists() else {}
for line in sys.stdin:
 if not line.strip():continue
 n,kind,target,group,cites,reason,notes=line.rstrip('\n').split('|')
 pid='P'+n.zfill(6); t=Path('packets/'+pid+'.txt').read_text()
 cs=[]
 for cite in cites.split(';'):
  atom,partner,dist,fate=cite.split(','); cs.append(dict(ligand_atom=atom,partner=partner,distance_A=float(dist),fate=fate))
 d[pid]=dict(pair_id=pid,analogue_smiles=re.search(r'analogue SMILES: (.+)',t)[1],reasoning=reason,changed_group=group,intent_source='inferred' if kind else 'none',intent_kind=kind,intent_target=target,contacts_cited=cs,direction_conflict='DIRECTION_CONFLICT' in notes,notes=notes)
 if 'REJECT' in notes:d[pid]['verdict']='REJECT';d[pid]['why']=notes
p.write_text(json.dumps(d,indent=2))
print('draft records',len(d))
