"""Dispatch independently qualified shards, under a single durable owner."""
from reconcile_shard import retryable
import os,json,subprocess,hashlib,fcntl,time,traceback
from pathlib import Path
D=Path(__file__).resolve().parent
root=Path.home()/'Documents/SARsmith/final'
registry=root/'biu'
registry.mkdir(exist_ok=True)
driver=Path.home()/'.claude/skills/submit-slurm-biu/slurm.sh'
base='/private/chechik-lab/harelsh2'
def ssh(command):
 return subprocess.check_output(['ssh','-oBatchMode=yes','-oConnectTimeout=10','harelsh2@slurm-login.lnx.biu.ac.il',command],text=True,timeout=50).strip()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def prioritize_hierarchy():
 # Transfer a pending slot to M5 only when its release is fully staged.
 if not (registry/'M5.staged').exists():return
 release=root/'release/M5.json'
 spec=json.loads(release.read_text())
 if not spec.get('qualified') or not spec.get('sealed') or spec['protocol_sha256']!=sha(root/'protocol.json'):return
 lines=ssh('squeue -h -u $USER -o "%i %j %T %E"').splitlines()
 jobs={line.split()[0]:line.split()[1:] for line in lines}
 for n,k in ((5,1),(6,2),(7,3),(0,4)):
  child=registry/f'DrugAssist-{n}'
  parent=registry/f'DrugAssist-{k}'
  if (child/'after').exists():continue
  a,b=[(d/'id').read_text().strip() for d in (child,parent)]
  if jobs.get(a)!=[f's12_DrugAssist_{n}','PENDING','(null)']:continue
  if jobs.get(b,[])[:2]!=[f's12_DrugAssist_{k}','PENDING']:continue
  if any(len(x)>2 and x[2].startswith('afterany:'+b+'(') for x in jobs.values()):continue
  assert a.isdigit() and b.isdigit()
  result=ssh(f'scontrol update JobId={a} Dependency=afterany:{b} && squeue -h -u $USER -j {a} -o "%E"')
  if result.startswith('afterany:'+b+'('):(child/'after').write_text(b)
def next_jobs():
 prioritize_hierarchy()
 release=root/'release'
 files=sorted(release.glob('*.json'))
 if not files:return
 active=ssh('squeue -h -r -u $USER -t RUNNING,PENDING,CONFIGURING,COMPLETING -o "%i %r"').splitlines()
 current={l.split()[0] for l in active if 'JobHeldUser' not in l}
 known={f.read_text().strip():f.parent for f in registry.glob('*/id')}
 parents={i:(known[i]/'after').read_text().strip() for i in current & known.keys() if (known[i]/'after').exists()}
 live_edges={i:j for i,j in parents.items() if j in current}
 budget=8-(len(current)-len(live_edges))
 if budget<0:return
 # One extra pending first shard per new method. One successor per occupied
 # slot; Slurm releases it only once the existing assignment terminates.
 tails=sorted((current & known.keys())-set(live_edges.values()),reverse=True)
 progress=json.loads((registry/'progress.json').read_text()) if (registry/'progress.json').exists() else {}
 failed={j['claim'] for j in progress.get('jobs',{}).values() if j['state'] in ('NODE_FAIL','TIMEOUT','PREEMPTED','FAILED')}
 tails.sort(key=lambda j:j in parents)
 candidates=[]
 for p in files:
  r=json.loads(p.read_text())
  if not(r['qualified'] and r['protocol_frozen'] and r['sealed'] and r['model']==p.stem):continue
  if r['model'] not in ['M0-Y','M0-HSY','M1','M3','M5','MolOptAgent-7B','Qwen3-8B','DrugAssist']:continue
  if sha(root/'protocol.json')!=r['protocol_sha256']:continue
  if not (registry/(p.stem+'.staged')).exists():continue
  for n in range(len(r['shards'])):
   if p.stem+'-'+str(n) in failed or not (registry/(p.stem+'-'+str(n))).exists():candidates.append((n,p,r))
 unavailable=set();added=[]
 for n,p,r in sorted(candidates,key=lambda v:(0 if v[1].stem in ('M3','M5') else 1,v[0],v[1].name)):
  if n>0 and p.stem in ('M3','M5') and sum(1 for j in current if j in known and known[j].name.startswith(p.stem+'-'))+sum(1 for m in added if m==p.stem)>=4:continue
  if budget<1 and (n!=0 or not tails):continue
  arm=p.stem
  if arm in unavailable:continue
  work=(registry/(arm+'.staged')).read_text().strip()
  assert work.startswith(base+'/biu-experiments/') and all(c.isalnum() or c in '/_-.' for c in work)
  if ssh(f'cd {work} && test -d {base}/models/{r["model_directory"]} && test $(df -Pk . | tail -1 | tr -s " " | cut -d" " -f4) -gt 20971520 && echo ok || true')!='ok':
   unavailable.add(arm)
   continue
  claim=registry/(arm+'-'+str(n))
  retry=claim.exists()
  if retry:
   if budget<1 or claim.name not in failed or not retryable(root,claim,p,work,ssh,current,progress):continue
   old=(claim/'id').read_text().strip()
  else:claim.mkdir()
  extra=[]
  if budget<1:
   parent=tails.pop()
   (claim/'after').write_text(parent)
   extra=['--dependency=afterany:'+parent]
  tag='s12_'+arm+'_'+str(n)
  env=dict(os.environ,ACCOUNT='ug_chechik',SLURM_WORKDIR=work,BIU_ROOT=base+'/biu-experiments')
  with (claim/'log').open('a') as log:
   j=subprocess.check_output(['bash',str(driver),'submit',str(D/'infer.sbatch'),'--job-name='+tag,*extra,
              f'--export=ALL,ARM={arm},SAR_SHARD={n},SAR_RELEASE={sha(p)}'],env=env,stderr=log,text=True,timeout=70).strip()
  assert j.isdigit()
  tmp=claim/'id.tmp'
  tmp.write_text(j)
  tmp.replace(claim/'id')
  if retry:
   if (claim/'after').exists():(claim/'after').rename(claim/('after.'+old))
   (claim/'retrying').rename(claim/('prior.'+old))
  added.append(arm)
  print('submitted',arm,n,j,flush=True)
  if not extra:budget-=1
if __name__=='__main__':
 lock=(registry/'owner').open('a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while True:
  try:next_jobs()
  except Exception:traceback.print_exc()
  (registry/'heartbeat').write_text(str(time.time()))
  time.sleep(120)
