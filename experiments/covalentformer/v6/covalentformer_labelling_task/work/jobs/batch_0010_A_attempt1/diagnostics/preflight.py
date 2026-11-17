import runpy,json,re,pathlib,collections
D=runpy.run_path('diagnostics/draft.py')['D']; ids=json.load(open('pair_ids.json'))
print('coverage',len(D),set(ids)-set(D),set(D)-set(ids))
for p,r in D.items():
 t=pathlib.Path('packets/'+p+'.txt').read_text(); rows={};site={};last=None
 for line in t.splitlines():
  m=re.match(r'^(\S+)\s+(\S{1,2})\s+(\S+\.\S+)\s+(\S+)\s+([0-9.]+)\s+(\S+)\s*\|\s*(.*)$',line)
  if m:last=m[1];rows.setdefault(last,[]).append((m[3],float(m[5]),m[7]))
  m=re.match(r'^\s+(\S+\.\S+)\s+([0-9.]+)\s+(\S+)\s*\|\s*polar partner:\s*(.*)$',line)
  if m and last:rows[last].append((m[1],float(m[2]),m[4]))
  m=re.match(r'^\s+(\S+)\s+(CHANGED|ATTACHMENT POINT|SUBSTITUTION BOUNDARY|MOVED)',line)
  if m:site[m[1]]=m[2]
 n=len(r['reasoning'].split());ns=len(re.split(r'(?<=[.!?])\s+',r['reasoning']))
 if n>70 or ns>2:print('CAP',p,n,ns)
 for c in r['contacts_cited']:
  matches=[v for v in rows.get(c['ligand_atom'],[]) if v[0]==c['partner'] and abs(v[1]-c['distance_A'])<.005]
  if not matches:print('ROW',p,c)
  elif any(x in matches[0][2] for x in ['uncertain','SUSPECT','NOT citable']): print('BARRED',p,c)
  if (c['fate']=='retained') == (c['ligand_atom'] in site):print('FATE',p,c,site.get(c['ligand_atom']))
 print(p,n,r['changed_group'],'|',r['reasoning'])
print('fates',collections.Counter(c['fate'] for r in D.values() for c in r['contacts_cited']))
