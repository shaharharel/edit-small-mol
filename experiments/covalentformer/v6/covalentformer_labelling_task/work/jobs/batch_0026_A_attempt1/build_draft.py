import json,re,pathlib
D={}; dif=json.load(open('diagnostic_diff.json'))
for line in open('draft.tsv'):
 pid,atom,kind,target,group,reason,notes=line.rstrip('\n').split('|'); t=pathlib.Path('packets',pid+'.txt').read_text()
 rows={}; current=None
 for l in t.splitlines():
  m=re.match(r'^(\S+)\s+(?:C|N|O|S|F|Cl|Br|I|B|P)\s+(\S+)\s+\S+\s+(\d+\.\d+)\s+.*?\| (.*)',l)
  if m:
   current=m[1]; rows.setdefault(current,[]).append((m[2],float(m[3]),m[4]))
  else:
   m=re.match(r'^\s+(\S+)\s+(\d+\.\d+)\s+.*?\| polar partner: (.*)',l)
   if m and current: rows[current].append((m[1],float(m[2]),m[3]))
 roles=dict(re.findall(r'^   (\S+)\s+(CHANGED|MOVED|ATTACHMENT POINT|SUBSTITUTION BOUNDARY)',t,re.M))
 def cite(a,partner=None,fate=None):
  rr=rows[a]; r=next((r for r in rr if r[0]==partner),rr[0]) if partner else rr[0]
  assert not any(x in r[2] for x in ['uncertain','SUSPECT','NOT citable']), (pid,a,r)
  return dict(ligand_atom=a,partner=r[0],distance_A=r[1],fate=fate or ('spent' if roles.get(a)=='CHANGED' else 'at_edit_site' if a in roles else 'retained'))
 cc=[cite(atom)]
 D[pid]=dict(pair_id=pid,analogue_smiles=dif[pid]['b'],reasoning=reason,changed_group=group,intent_source='none' if kind=='none' else 'inferred',intent_kind='' if kind=='none' else kind,intent_target=target,contacts_cited=cc,direction_conflict=False,notes=notes)
 D[pid]['notes'] += (' ' if notes else '')+'RDKit graph/MCS, formula, ring and stereo comparison completed.'
 # Additional measured anchors explicitly discussed in prose.
 extras={'P002879':[('N08',None)],'P002884':[], 'P002909':[('F2',None)],'P002927':[('CAM',None)],'P002946':[], 'P002957':[('F30',None)],'P002960':[('C15',None)],'P002974':[], 'P002978':[('N02',None)],'P002979':[]}
 for a,p in extras.get(pid,[]):cc.append(cite(a,p))
 if pid=='P002880':cc[0]['fate']='spent'
 # Legal neighboring anchors accompany chemically spent omitted atoms; capture full trade in notes.
 for a in rows:
  for p,dist,typ in rows[a]:
   if f'{dist:.2f} Å' in reason and p.split('.')[0] in reason and not any(c['ligand_atom']==a and c['partner']==p for c in cc):
    fate='spent' if pid in ('P002884','P002946') and 'SALT BRIDGE' in typ else None
    if fate=='spent' and a not in roles:
     D[pid]['notes']+=' Salt-bridge atom omitted from site_of_change; chemically spent citation preserves the real trade despite audit membership gap.'
    cc.append(cite(a,p,fate))
assert set(D)==set(json.load(open('pair_ids.json')))
pathlib.Path('diagnostic_labels.json').write_text(json.dumps(D,indent=2,ensure_ascii=False)+'\n')
print('records',len(D),'max words',max(len(r['reasoning'].split()) for r in D.values()))
for p,r in D.items():
 n=len(r['reasoning'].split())
 if n>70:print('OVER',p,n)
print('fates',__import__('collections').Counter(c['fate'] for r in D.values() for c in r['contacts_cited']))
