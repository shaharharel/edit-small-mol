"""Local scheduled campaign checks, plus a single hourly desktop report."""
import sys,os,fcntl,time,json,datetime as dt,subprocess,concurrent.futures,traceback
from pathlib import Path
from hourly import status,notify,final,d
from preempt import claims,ensure_vm,reconcile
state=Path.home()/'.sarsmith'
def check_one(h,c):
 result=[]
 if c is not None:
  if not ensure_vm(h,c):
   result.append('restart '+c.name)
   notify('Preemption detected. Restarted '+h.upper()+' for '+c.name)
   for j in range(8):
    time.sleep(15)
    try:
     out=reconcile(h,c)
     break
    except subprocess.CalledProcessError:
     if j==7:raise
  else:out=reconcile(h,c)
  n=int(out.split('count=')[1].split()[0])
  code=out.split('exit=')[-1].strip() if 'exit=' in out else 'active' if 'alive' in out else 'resuming'
  tmp=c/'probe.tmp'
  tmp.write_text(json.dumps([str(n),code]))
  tmp.replace(c/'probe')
  if 'exit=' in out:
   code=out.split('exit=')[-1].strip()
   return result+[f'{c.name} {n} queries exit={code}']
  p=state/(c.name+'.progress')
  if not p.exists() or p.read_text()!=str(n):p.write_text(str(n))
  if time.time()-p.stat().st_mtime>1200:raise RuntimeError(c.name+' no new queries for 20 minutes')
  result.append(c.name+' '+str(n)+' queries')
 if not result:
  from lane_status import probe
  baseline=probe(h,state)
  if baseline:return baseline
  gpu=subprocess.check_output(['gcloud','compute','ssh','ai-gpu-a100'+('-b' if h=='b' else ''),'--zone=us-central1-'+h,'--tunnel-through-iap','--command','nvidia-smi --query-compute-apps=pid --format=csv,noheader'],timeout=70,text=True).strip()
  if not gpu:raise RuntimeError(h+' idle, no current shard')
  result.append('GPU occupied')
 return result
def check(h):
 result=[];errors=[]
 # Check newly assigned work first. A terminal shard must never mask another claim.
 for c in sorted(claims(h),key=lambda d:(d/'owner').stat().st_mtime,reverse=True):
  try:result.extend(check_one(h,c))
  except Exception as exc:
   traceback.print_exc()
   errors.append(f'{c.name} {str(exc)[:100]}')
 if not result and not errors:result=check_one(h,None)
 if not any(' queries' in v and 'exit=' not in v for v in result):
  errors.extend(v for v in result if 'exit=' in v and not v.endswith('exit=0'))
 for v in result:
  if 'exit=' in v and not v.endswith('exit=0') and len(list((final/'biu'/v.split()[0]).glob('resume-*.json')))>=2:
   errors.append('Retry limit '+v)
 return result,errors
def run(mode):
 now=dt.datetime.now()
 lock=(state/(mode+'.lock')).open('a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 log={'time':now.isoformat(),'mode':mode}
 alerts=[]
 if mode=='check':
  with concurrent.futures.ThreadPoolExecutor(2) as pool:
   tasks={h:pool.submit(check,h) for h in 'ab'}
   for h,f in tasks.items():
    try:
     log[h],issues=f.result()
     alerts.extend(h+' '+v for v in issues)
    except Exception as e:
     traceback.print_exc()
     alerts.append(h+' '+str(e)[:110])
  for name,age in [('health.json',240),('queue.json',420),('biu/progress.json',540),('biu/heartbeat',540)]:
   if time.time()-(final/name).stat().st_mtime>age:alerts.append(name+' stale')
  jobs=json.loads((final/'biu/progress.json').read_text())['jobs']
  from collections import Counter
  log['BIU']=dict(Counter(j['state'] for j in jobs.values()))
  log['local_alerts']=json.loads((final/'health.json').read_text())['alerts']
  for a in log['local_alerts']:
   if 'sign-in required' in a or 'worker error' in a or 'BIU ' in a:alerts.append(a)
  if alerts:notify('Action required · '+' · '.join(alerts))
 else:
  report,brief=status()
  for host in 'ab':
   path=state/('baseline-'+host+'.json')
   if path.exists() and time.time()-path.stat().st_mtime<900:
    line=host.upper()+' '+path.read_text()
    report=line+'\n'+report
    brief=line+' '+brief
  stamp=now.strftime('%Y%m%d-%H00')
  receipt=state/(stamp+'.sent')
  if receipt.exists() and mode=='report':return
  if mode=='report':(d/('status-'+stamp+'.md')).write_text(report)
  notify(brief)
  if mode=='report':receipt.write_text(brief)
  log['notification']=brief
 log['alerts']=alerts
 with (state/'runs.jsonl').open('a') as f:print(json.dumps(log),file=f)
 print(log,flush=True)
if __name__=='__main__':run(sys.argv[1])
