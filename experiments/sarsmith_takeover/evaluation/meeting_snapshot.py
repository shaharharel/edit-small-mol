import json,tarfile,io,subprocess,concurrent.futures,datetime,hashlib
from register import *
F=H/'SARsmith/final';dest=F.parent/'Meeting';P=dest/'inputs'
tags=json.loads((F/'protocol.json').read_text())['frozen_methods']
assert sha(F/'protocol.json')==json.loads((F/'selection_locked.json').read_text())['protocol_sha256']
qs=[json.loads(l)['query_id'] for l in (F/'test_XG.jsonl').read_text().splitlines()]
assert len(set(qs))==520
def load(m):
 out=P/m;out.mkdir(exist_ok=True,parents=True)
 def save(q,b):
  assert q in qs
  d=json.loads(b);assert [r['attempt_index'] for r in d['attempts']]==list(range(20)) and all(r['query_id']==q for r in d['attempts'])
  f=out/(q+'.json')
  if f.exists():assert f.read_bytes()==b
  else:f.write_bytes(b)
 def extract(stream):
  with tarfile.open(fileobj=stream,mode='r:*') as t:
   for f in t:
    if f.isfile() and f.name.endswith('.json'):save(Path(f.name).stem,t.extractfile(f).read())
 for p in (F/'sealed'/m).glob('*.json'):save(p.stem,p.read_bytes())
 for f in (F/'biu').glob(m+'-*/sealed.tar'):
  with f.open('rb') as s:extract(s)
 for f in (F/'biu').glob(m+'-*/owner'):
  if (f.parent/'sealed.tar').exists() or not f.read_text().startswith('a100-'):continue
  h=f.read_text().strip()[-1]
  cmd=f'cd /mnt/covfout/sarsmith/final1229/{f.parent.name} && if test -d sealed/{m}; then find sealed/{m} -name "*.json" -type f |tar czf - -T -;else tar czf - -T /dev/null;fi'
  extract(io.BytesIO(subprocess.check_output(['gcloud','compute','ssh','ai-gpu-a100'+('-b' if h=='b' else ''),'--zone=us-central1-'+h,'--tunnel-through-iap','--command',cmd],timeout=120)))
 staged=F/'biu'/(m+'.staged')
 if staged.exists() and len(list(out.glob('*.json')))<520:
  wd=staged.read_text().strip();assert re.fullmatch('/private/chechik-lab/harelsh2/biu-experiments/sar12_[a-zA-Z0-9_-]+',wd)
  cmd=f'cd {wd} && if test -d sealed/{m};then find sealed/{m} -type f -name "*.json"|tar czf - -T -;else tar czf - -T /dev/null;fi'
  extract(io.BytesIO(subprocess.check_output(['ssh','-oBatchMode=yes','harelsh2@slurm-login.lnx.biu.ac.il',cmd],timeout=180)))
 return {f.stem for f in out.glob('*.json')}
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(4) as pool:sets=dict(zip(tags,pool.map(load,tags)))
 # Descending manifest order matches the GCP queue. Preserve the initial intersection before adding new completions.
 ids=[q for q in reversed(qs) if q in sets['M3']&sets['M5']]
 first=dest/'initial.json'
 if not first.exists():first.write_text(json.dumps(ids))
 initial=json.loads(first.read_text());assert set(initial)<=set(ids)
 order=initial+[q for q in ids if q not in initial]
 frozen=dest/'common100.json'
 if len(order)>=100 and not frozen.exists():
  with frozen.open('x') as f:json.dump(order[:100],f)
 panel=json.loads(frozen.read_text()) if frozen.exists() else order
 assert set(panel)<=set(ids)
 doc=dict(time=datetime.datetime.now().isoformat(),counts={m:len(v) for m,v in sets.items()},intersection=len(ids),panel=panel,publication_order='initial intersection then new common completions, descending frozen test manifest order',sha=sha(F/'test_XG.jsonl'))
 (dest/'snapshot.json').write_text(json.dumps(doc,indent=2));print(doc['counts'],len(ids),len(panel))
