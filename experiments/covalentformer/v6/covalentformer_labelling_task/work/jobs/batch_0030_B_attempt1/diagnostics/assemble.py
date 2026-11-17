import re,json
from pathlib import Path
ids=json.load(open('pair_ids.json')); graphs=json.load(open('diagnostics/graphs.json')); out={}
for line in Path('diagnostics/labels.tsv').read_text().splitlines():
 p,kind,target,cites,change,reason=line.split('\t');t=Path('packets/'+p+'.txt').read_text()
 rows={}
 for l in t.splitlines():
  m=re.match(r'^(\S+)\s+(?:C|N|O|S|P|F|Cl|Br|I|B|Se|Si)\s+(\S+)\s+\S+\s+(\d+\.\d+)\s+.*?\| (.*)',l)
  if m:rows[m[1]]=(m[2],float(m[3]),m[4])
 cs=[]
 for x in cites.split(';'):
  atom,fate=x.split(':'); partner,dist,typ=rows[atom];cs.append(dict(ligand_atom=atom,partner=partner,distance_A=dist,fate=fate))
 d=graphs[p]; notes=f"Independent RDKit graph/MCS comparison: {d['A']['formula']} -> {d['B']['formula']}; ring sizes {d['A']['rings']} -> {d['B']['rings']}. "
 if d['MCS_timeout']:notes+='MCS search timed out with a partial match; connectivity and stereo also inspected directly from SMILES. '
 if 'ROTATABLE-H' in t:notes+='Polar contacts involving rotatable donors are not proof of an observed hydrogen orientation. '
 if 'SYMMETRY' in t:notes+='Symmetry-equivalent atom identities are not interpreted as physical motion. '
 if 'only' in t and 'APART' in t:notes+='Near-simultaneous deposition order is weak direction evidence. '
 out[p]=dict(pair_id=p,analogue_smiles=re.search(r'analogue SMILES: (.+)',t)[1],reasoning=reason,changed_group=change,intent_source='none' if kind=='none' else 'inferred',intent_kind='' if kind=='none' else kind,intent_target=target,contacts_cited=cs,direction_conflict=False,notes=notes.strip())
assert list(out)==ids
Path('diagnostics/draft.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
for p,r in out.items():
 if len(r['reasoning'].split())>70:print('LONG',p,len(r['reasoning'].split()))
 t=Path('packets/'+p+'.txt').read_text();site=t.split('site_of_change --')[-1]
 for c in r['contacts_cited']:
  line=next((l for l in site.splitlines() if re.match(r'^\s+'+re.escape(c['ligand_atom'])+r'\s',l)),'')
  if (not line and c['fate']!='retained') or (line and c['fate']=='retained'):print('ROLE',p,c,line)
print('records',len(out))
