import sys,re,json
sys.path.insert(0,'diagnostics'); from draft import rows
sys.path.insert(0,'tools'); from check_contacts_against_evidence import read_evidence
issues=[]
for pid,r in rows.items():
 e=read_evidence('packets/'+pid+'.txt')[pid]
 for c in r['contacts_cited']:
  matches=[x for x in e['rows'].get(c['ligand_atom'],[]) if x[0]==c['partner'] and abs(float(x[1])-c['distance_A'])<.005]
  if not matches: issues.append((pid,'missing row',c))
  elif any('uncertain' in x[2] or 'SUSPECT' in x[2] for x in matches): issues.append((pid,'uncertain',c))
  site=e['site'].get(c['ligand_atom'])
  if (c['fate']=='retained') == bool(site): issues.append((pid,'fate membership',c,site))
  if c['fate']=='at_edit_site' and site=='CHANGED': issues.append((pid,'kept changed',c))
  if c['fate']=='spent' and site and site!='CHANGED': issues.append((pid,'spent kept review',c,site))
  if c['partner'].split('.')[0] not in r['reasoning']: issues.append((pid,'citation unmentioned',c))
 sents=re.split(r'(?<=[.!?])\s+',r['reasoning'])
 if len(sents)>2: issues.append((pid,'sentences',len(sents)))
print(json.dumps(issues,indent=2))
print('coverage',len(rows),'citations',sum(len(x['contacts_cited']) for x in rows.values()))
x=json.load(open('diagnostics/graphs.json'))
for k in list(x)[110:]: print(k,x[k]['formula'],x[k]['rings'],x[k]['stereo'],x[k]['mcs_atoms'],x[k]['unmatched'])
