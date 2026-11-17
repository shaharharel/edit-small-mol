exec(open('draft_labels.py').read())
import sys
sys.path.insert(0,'tools')
import _intent_schema as s
sch=s.load()
ids=json.load(open('pair_ids.json'))
print('coverage',len(D),set(ids)-set(D))
for p,r in D.items():
 w=sch.words(r['reasoning']); ns=len(sch.sentences(r['reasoning']))
 if w>70 or ns>2: print('CAP',p,w,ns)
 t=Path('packets/'+p+'.txt').read_text(); sites=t.split('site_of_change --')[1]
 for c in r['contacts_cited']:
  a=c['ligand_atom']; mat=re.search(r'^\s*'+re.escape(a)+r'\s+(CHANGED|MOVED|ATTACHMENT|SUBSTITUTION)',sites,re.M)
  if c['fate']=='retained' and mat: print('RETAIN SITE',p,c)
  if c['fate']!='retained' and not mat: print('NOT SITE',p,c)
  pat=r'^'+re.escape(a)+r'\s+\S+\s+'+re.escape(c['partner'])+r'\s+\S+\s+([\d.]+).*'
  row=re.search(pat,t,re.M)
  if not row or abs(float(row[1])-c['distance_A'])>.005: print('ROW',p,c, row[0] if row else None)
  elif any(v in row[0] for v in ['uncertain','SUSPECT','NOT citable']): print('BAD ROW',p,row[0])
print('timeouts',sum(v['timeout'] for v in json.load(open('diagnostic_graphs.json')).values()))
