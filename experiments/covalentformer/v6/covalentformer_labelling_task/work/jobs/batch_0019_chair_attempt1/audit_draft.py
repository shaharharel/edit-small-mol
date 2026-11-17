import json,re,pathlib,collections
D=json.load(open('chair_draft.json')); errs=[]
for k,r in D.items():
 t=pathlib.Path('packets',k+'.txt').read_text(); rows={};last=None
 for line in t.splitlines():
  m=re.match(r'^(\S+)\s+\S{1,2}\s+(\S+\.\S+)\s+\S+\s+([0-9.]+)\s+\S+\s*\|\s*(.*)',line)
  if m:last=m[1];rows.setdefault(last,[]).append((m[2],float(m[3]),m[4]));continue
  m=re.match(r'^\s+(\S+\.\S+)\s+([0-9.]+)\s+\S+\s*\|\s*polar partner:\s*(.*)',line)
  if m and last:rows[last].append((m[1],float(m[2]),m[3]))
 sites=dict(re.findall(r'^\s+(\S+)\s+(CHANGED|ATTACHMENT POINT|SUBSTITUTION BOUNDARY|MOVED)',t,re.M))
 for c in r['contacts_cited']:
  found=[x for x in rows.get(c['ligand_atom'],[]) if x[0]==c['partner'] and abs(x[1]-c['distance_A'])<.005]
  if not found:errs.append((k,'missing',c))
  elif any(s in found[0][2] for s in ['uncertain','SUSPECT','NOT citable']):errs.append((k,'barred',c))
  if (c['fate']=='retained') == (c['ligand_atom'] in sites):errs.append((k,'fate',c))
  if found and c['fate']=='at_edit_site' and sites.get(c['ligand_atom'])=='CHANGED':errs.append((k,'at-site deleted',c))
 nums=re.findall(r'\d+\.\d+',r['reasoning'])
 for num in nums:
  if not any(abs(float(num)-q[1])<.005 for c in r['contacts_cited'] for q in rows.get(c['ligand_atom'],[]) if q[0]==c['partner']):errs.append((k,'uncited decimal',num))
 print(k,r['verdict'],len(r['reasoning'].split()),r['intent_kind'],r['intent_target'])
print('ERRORS',errs)
print('fates',collections.Counter(c['fate'] for r in D.values() for c in r['contacts_cited']))
