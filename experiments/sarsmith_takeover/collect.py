"""Reconcile job states and counts. Do not read sealed rows until model selection locks."""
import json,subprocess,time,traceback,os,sys,hashlib
from pathlib import Path
from biu_production import ssh,root,registry,sha
def tick():
 ids={f.read_text().strip():f.parent.name for f in registry.glob('*/id')}
 if not ids:return {}
 assert all(i.isdigit() for i in ids)
 states=ssh('sacct -X -n -P -j '+','.join(ids)+' -o JobID,State,ExitCode')
 jobs={r[0]:dict(claim=ids[r[0]],state=r[1],exit=r[2]) for row in states.splitlines() if (r:=row.split('|'))[0] in ids}
 report={'jobs':jobs,'progress':{},'checked':time.time()}
 lock=root/'selection_locked.json'
 for f in registry.glob('*.staged'):
  m=f.stem
  wd=f.read_text().strip()
  assert wd.startswith('/private/chechik-lab/harelsh2/biu-experiments/') and all(c.isalnum() or c in '/_-.' for c in wd)
  count=int(ssh(f'cd {wd}; if test -d sealed/{m}; then find sealed/{m} -name "*.json" -type f | wc -l; else echo 0; fi'))
  report['progress'][m]=count
  if count!=520 or not lock.exists():continue
  assert json.loads(lock.read_text())['protocol_sha256']==sha(root/'protocol.json')
  local=root/'sealed'/m
  if len(list(local.glob('*.json')))==520:continue
  local.mkdir(parents=True,exist_ok=True,mode=0o700)
  subprocess.run(['rsync','-rt','--ignore-existing','--include=*.json','--exclude=*','-e','ssh -oBatchMode=yes','harelsh2@slurm-login.lnx.biu.ac.il:'+wd+'/sealed/'+m+'/',str(local)+'/'],timeout=900,check=True)
 return report
def score_if_ready():
 if not (root/'selection_locked.json').exists():return
 complete=sorted(f.name for f in (root/'sealed').iterdir() if f.is_dir() and len(list(f.glob('*.json')))==520)
 last=root/'scored.json'
 if not complete or (last.exists() and json.loads(last.read_text())==complete):return
 subprocess.run([sys.executable,'-B',str(Path(__file__).parent/'evaluation/official.py')],check=True)
 last.write_text(json.dumps(complete))
if __name__=='__main__':
 while True:
  try:
   status=tick()
   tmp=registry/'progress.tmp'
   tmp.write_text(json.dumps(status));tmp.replace(registry/'progress.json')
   score_if_ready()
  except Exception:traceback.print_exc()
  time.sleep(150)
