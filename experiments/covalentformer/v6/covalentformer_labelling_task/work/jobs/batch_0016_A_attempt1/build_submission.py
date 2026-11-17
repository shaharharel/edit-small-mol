import re,json
from pathlib import Path
ids=json.loads(Path('pair_ids.json').read_text()); graphs=json.loads(Path('graph_diagnostics.json').read_text());data={}
for line in Path('draft_labels.tsv').read_text().splitlines():
 pid,kind,target,anchors,change,reason,notes=line.split('|')
 t=Path('packets',pid+'.txt').read_text(); rows={};last=None
 for l in t.splitlines():
  m=re.match(r'^(\S+)\s+([A-Za-z]{1,2})\s+(\S+\.\S+)\s+(\S+)\s+([\d.]+)\s+\S+\s*\|\s*(.*)$',l)
  if m:
   last=m[1];rows.setdefault(last,[]).append((m[3],float(m[5]),m[6]))
  else:
   m=re.match(r'^\s+(\S+\.\S+)\s+([\d.]+)\s+\S+\s*\|\s*polar partner: (.*)$',l)
   if m and last:rows[last].append((m[1],float(m[2]),m[3]))
 contacts=[]
 for ref in anchors.split(','):
  atom,fate=ref.split(':');want=None
  if '@' in fate:fate,want=fate.split('@')
  rr=rows[atom];r=next(x for x in rr if x[0]==want) if want else rr[0]
  assert not any(w in r[2] for w in ['uncertain','SUSPECT','NOT citable','no contact within']), (pid,atom,r)
  contacts.append(dict(ligand_atom=atom,partner=r[0],distance_A=r[1],fate={'s':'spent','r':'retained','e':'at_edit_site'}[fate]))
 g=graphs[pid]
 gn='RDKit graph/MCS checked; formulas '+ ' -> '.join(g['formula'])+'; ring sizes '+str(g['rings'][0])+' -> '+str(g['rings'][1])+'; stereocentres '+str(len(g['stereo'][0]))+' -> '+str(len(g['stereo'][1]))+'.'
 if pid==ids[0]:notes='Contract v10; body sha256:ef1dc3588630. '+notes
 data[pid]=dict(pair_id=pid,analogue_smiles=re.search(r'^analogue SMILES: (.*)$',t,re.M)[1],reasoning=reason,changed_group=change,intent_source='none' if kind=='none' else 'inferred',intent_kind='' if kind=='none' else kind,intent_target='' if kind=='none' else target,contacts_cited=contacts,direction_conflict=False,notes=(notes+' '+gn).strip())
assert set(data)==set(ids)
# Draft validation without touching final output.
import sys
sys.path.insert(0,'tools')
import _intent_schema as sch
schema=sch.load()
for pid,r in data.items():
 assert schema.words(r['reasoning'])<=70,(pid,'words')
 assert len(schema.sentences(r['reasoning']))<=2,(pid,schema.sentences(r['reasoning']))
Path('own_draft_batch_0016_labA.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
print('Draft complete:',len(data),'pairs;',sum(len(r['contacts_cited']) for r in data.values()),'citations')
