import draft_labels as d
import json,re
from pathlib import Path
ids=json.loads(Path('pair_ids.json').read_text())
print('coverage',len(d.out),set(ids)-d.out.keys())
for p,v in d.out.items():
 t=Path('packets/'+p+'.txt').read_text(); n=len(v['reasoning'].split())
 if n>70:print('CAP',p,n)
 for c in v['contacts_cited']:
  a=re.escape(c['ligand_atom']);part=re.escape(c['partner']);dist=c['distance_A']
  rows=re.findall(r'^'+a+r'\s+\S+\s+(\S+)\s+\S+\s+([\d.]+).*$',t,re.M)
  if not any(b==c['partner'] and abs(float(x)-dist)<.005 for b,x in rows):
   # permit polar partner belonging to owning atom
   block=re.search(r'^'+a+r'\s+.*(?:\n +.*)*',t,re.M)
   if not block or not re.search(part+r'\s+'+f'{dist:.2f}',block[0]):print('ROW',p,c,rows)
  site=re.search(r'^   '+a+r'\s+(.+)',t,re.M)
  if c['fate']=='retained' and site:print('RETAINED SITE',p,c,site[1])
  if c['fate']!='retained' and not site:print('OUTSIDE SITE',p,c)
print('lengths',min(len(v['reasoning'].split()) for v in d.out.values()),max(len(v['reasoning'].split()) for v in d.out.values()))
