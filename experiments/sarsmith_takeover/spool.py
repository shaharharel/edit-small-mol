"""Transfer opaque completed shards independently of the BIU connection."""
from pathlib import Path
import subprocess,time,traceback,tarfile,json
from biu_production import root,registry
def publish(claim):
 m,i=claim.name.rsplit('-',1)
 wd=(registry/(m+'.staged')).read_text().strip()
 assert wd.startswith('/private/chechik-lab/harelsh2/biu-experiments/sar12_') and all(c.isalnum() or c in '/_-.' for c in wd)
 lo,hi=json.loads((root/'release'/(m+'.json')).read_text())['shards'][int(i)]
 names={'sealed/'+m+'/'+json.loads(l)['query_id']+'.json' for l in (root/'test_XG.jsonl').read_text().splitlines()[lo:hi]}
 path=claim/'sealed.tar'
 with tarfile.open(path) as t:
  assert set(t.getnames())==names and all(x.isfile() and x.size>0 for x in t)
 with path.open('rb') as f:
  subprocess.run(['ssh','-oBatchMode=yes','-oConnectTimeout=8','harelsh2@slurm-login.lnx.biu.ac.il',f'umask 077; cd {wd} && tar xf - --skip-old-files'],stdin=f,timeout=180,check=True)
 (claim/'delivered').write_text(str(hi-lo))
if __name__=='__main__':
 while True:
  for f in registry.glob('*/sealed.tar'):
   claim=f.parent
   if (claim/'delivered').exists() or not (registry/(claim.name.rsplit('-',1)[0]+'.staged')).exists():continue
   try:publish(claim)
   except Exception:traceback.print_exc()
  time.sleep(100)
