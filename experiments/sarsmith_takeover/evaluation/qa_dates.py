from scaffold_qa import *
import subprocess,time
from urllib.parse import quote
m=metadata();out=qa/'dates';out.mkdir(exist_ok=True)
for p in sorted(set(t['paper'] for t in refs.values())):
 doi=m[p]['doi'];f=out/(p+'.json')
 if f.exists():continue
 try:
  doc=json.loads(subprocess.check_output(['curl','-fsSL','--max-time','7','https://api.crossref.org/works/'+quote(doi,safe='/')]))['message']
  assert doc['DOI'].lower()==doi.lower()
  f.write_text(json.dumps(dict(paper=p,doi=doi,**{k:doc[k]['date-parts'][0] for k in ['published','published-online','published-print','issued'] if k in doc})))
 except Exception as e:print(str(e)[:120])
 time.sleep(.25)
