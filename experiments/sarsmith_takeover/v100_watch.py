from biu_production import registry,sha,root
import sys,time,subprocess,json,os,traceback
from pathlib import Path
cmd=['gcloud','compute','ssh','ai-gpu','--zone=us-central1-c','--tunnel-through-iap','--command']
def tick():
 shards=json.loads((root/'release/DrugAssist.json').read_text())['shards']
 for i,(lo,hi) in enumerate(shards):
  claim=registry/('DrugAssist-'+str(i))
  if not (claim/'owner').exists() or (claim/'delivered').exists():continue
  status=subprocess.check_output(cmd+[f"""cd ~/sar1229/shard{i} || exit 1
find sealed/DrugAssist -type f -name '*.json' 2>/dev/null|wc -l
if test -s exit;then cat exit; elif kill -0 $(cat pid) 2>/dev/null;then echo active;else echo missing;fi"""],text=True,timeout=70).split()
  (claim/'status').write_text(json.dumps(status))
  if status[1]=='active':return
  if status!=[str(hi-lo),'0']:raise RuntimeError((i,status))
  wd=(registry/'DrugAssist.staged').read_text().strip()
  assert wd.startswith('/private/chechik-lab/harelsh2/biu-experiments/sar12_DrugAssist_') and wd.split('_')[-1].isalnum()
  with subprocess.Popen(cmd+[f'cd ~/sar1229/shard{i} && tar cf - sealed/DrugAssist/*.json'],stdout=subprocess.PIPE) as proc:
   subprocess.run(['ssh','-oBatchMode=yes','harelsh2@slurm-login.lnx.biu.ac.il',f'umask 077; cd {wd} && tar xf - --skip-old-files'],stdin=proc.stdout,timeout=180,check=True)
   assert proc.wait()==0
  (claim/'delivered').write_text(str(hi-lo))
 for i in reversed(range(len(shards))):
  slot=registry/('DrugAssist-'+str(i))
  if not slot.exists() or ((slot/'prior-biu-id').exists() and not (slot/'owner').exists() and not (slot/'transfer-lock').exists()):
   subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('v100_shard.py')),str(i)],check=True)
   return
if __name__=='__main__':
 while True:
  try:tick()
  except Exception:traceback.print_exc()
  time.sleep(120)
