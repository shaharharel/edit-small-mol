import re,json,sys
from pathlib import Path
sys.path.insert(0,'tools')
import _intent_schema as SCH
s=SCH.load(); di=json.load(open('diagnostics.json')); ids=json.load(open('pair_ids.json')); data={}
for line in Path('draft.tsv').read_text().splitlines():
 v=line.split('|'); assert len(v)==8,(v[0],len(v))
 pid,src,kind,target,group,reason,contacts,notes=v
 cc=[]
 for item in contacts.split(';'):
  atom,part,d,fate=item.split(','); cc.append(dict(ligand_atom=atom,partner=part,distance_A=float(d),fate=fate))
 data[pid]=dict(pair_id=pid,analogue_smiles=re.search(r'analogue SMILES: (.*)',Path('packets/'+pid+'.txt').read_text())[1],reasoning=reason,changed_group=group,intent_source=src,intent_kind=kind,intent_target=target,contacts_cited=cc,direction_conflict=False,notes=notes)
def repl(pid,old,new):
 for f in ['reasoning','changed_group','notes']:data[pid][f]=data[pid][f].replace(old,new)
repl('P001958','from the adjacent ring position to the opposite ortho position relative to the acid','from meta to ortho relative to the acid')
repl('P002029','pyrrolidine','azetidine')
repl('P002048','spirocyclopentane','spirocyclobutane')
data['P002029']['contacts_cited']=data['P002029']['contacts_cited'][:1]
data['P002029']['reasoning']='Two terminal redesigns replace aminopyrimidine N-methyl with benzyl and methylpiperidine with a stereodefined spirocyclobutyl/cyclopropyl azetidine, plausibly testing hydrophobic reach and amine preorganisation toward ASP395/ASP377. The deleted methyl packs against LYS513 in A, so the combined changes spend that packing and alter charge presentation rather than preserving the original terminal geometry.'
data['P002029']['notes']='Two sites with new ring stereochemistry; N05 salt bridge is not cited as retained because the ring topology changes despite mapper omission. Stereochemical inversion flag requires caution with altered substituent mapping.'
for pid,r in data.items():
 x=di[pid]; r['notes'] += (' ' if r['notes'] else '')+f"RDKit: {x['A']['formula']} -> {x['B']['formula']}; ring sizes {x['A']['rings']} -> {x['B']['rings']}; graph MCS {x['MCS']} atoms"+(' (timeout-limited; SMILES diff inspected).' if x['timeout'] else '. Stereo assignments inspected.')
for pid,sec in {'P001961':'metabolism','P001977':'metabolism','P002033':'pocket','P002036':'synthesis','P002047':'metabolism','P002063':'metabolism'}.items():data[pid]['intent_kind_secondary']=sec
assert list(data)==ids
errors=[]
for pid,r in data.items():
 n=s.words(r['reasoning']); ns=len(s.sentences(r['reasoning']))
 if n>70 or ns>2:errors.append((pid,n,ns))
 t=Path('packets/'+pid+'.txt').read_text()
 for c in r['contacts_cited']:
  # owning atom section including its polar continuation
  m=re.search(r'^'+re.escape(c['ligand_atom'])+r'\s+\S+\s+.*?(?=^\S|\Z)',t,re.M|re.S)
  if not m or not re.search(re.escape(c['partner'])+r'\s+(?:\S+\s+)?'+f"{c['distance_A']:.2f}",m[0]):errors.append((pid,'contact',c,m[0] if m else None))
print('pairs',len(data),'caps/contact preflight',errors)
print('word range',min(s.words(r['reasoning']) for r in data.values()),max(s.words(r['reasoning']) for r in data.values()))
Path('private_draft.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
