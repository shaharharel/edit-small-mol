exec(open('draft.py').read())
import re,collections,hashlib
from pathlib import Path
bad=[]
for pid,r in out.items():
 t=Path('packets/'+pid+'.txt').read_text(); rows=collections.defaultdict(list); last=None
 site={m[1]:m[2] for m in re.finditer(r'^\s+([A-Z0-9\'\*]+)\s+(CHANGED|ATTACHMENT POINT|SUBSTITUTION BOUNDARY|MOVED)',t,re.M)}
 for line in t.splitlines():
  m=re.match(r'^(\S+)\s+(\S{1,2})\s+(\S+\.\S+)\s+(\S+)\s+([\d.]+)\s+\S+\s*\|\s*(.*)',line)
  if m:last=m[1];rows[last].append((m[3],float(m[5]),m[6]))
  m=re.match(r'^\s+(\S+\.\S+)\s+([\d.]+)\s+\S+\s*\|\s*polar partner: (.*)',line)
  if m:rows[last].append((m[1],float(m[2]),m[3]))
 for c in r['contacts_cited']:
  a=c['ligand_atom'];match=[z for z in rows[a] if z[0]==c['partner'] and abs(z[1]-c['distance_A'])<.005]
  if not match:bad.append((pid,'row mismatch',c))
  elif any('uncertain' in z[2] or 'SUSPECT' in z[2] for z in match):bad.append((pid,'uncertain',c))
  if (c['fate']=='retained')==(a in site):bad.append((pid,'fate/site',a,c['fate'],site.get(a)))
  if c['fate']=='at_edit_site' and site.get(a)=='CHANGED':bad.append((pid,'deleted at_edit',a))
 for dec in re.findall(r'\b\d+\.\d+\b',r['reasoning']):
  if float(dec)!=4.0 and not any(abs(float(dec)-z[1])<.005 for rr in rows.values() for z in rr):bad.append((pid,'prose decimal',dec))
print('PRIVATE AUDIT',bad)
print('contract body',hashlib.sha256(b''.join(Path('briefs/REVIEWER.md').read_bytes().splitlines(keepends=True)[7:])).hexdigest())
print('sentences/words',[(p,len(r['reasoning'].split())) for p,r in out.items() if len(re.split(r'(?<=[.!?])\s+',r['reasoning']))>2 or len(r['reasoning'].split())>70])
