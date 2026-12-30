"""Local alert watcher, independent of the dispatcher lock and its network probes."""
from pathlib import Path
import datetime as dt,time,json,subprocess
root=Path.home()/'Documents/SARsmith'
d=root/'campaign0959'
def alerts():
 now=dt.datetime.now()
 lines=(d/'events.jsonl').read_text().splitlines()
 events=[json.loads(l) for l in lines[-10:]]
 e=events[-1]
 if (now-dt.datetime.fromisoformat(e['time'])).total_seconds()>420:yield 'Dispatcher stale'
 q=json.loads((root/'final/queue.json').read_text())
 if time.time()-q['checked']>420:yield 'Queue probe stale'
 for h in ['a','b','biu','v']:
  host=e.get(h,{})
  if host.get('error'):yield h+' '+host['error']
  if q.get(h+'_error'):yield h+' '+q[h+'_error'][:70]
  for run,r in host.get('runs',{}).items():
   if r.get('done'):continue
   if r.get('free',99)<4:yield run+' storage low'
   if r.get('error'):yield run+' read failed'
   if r.get('n') and len(events)>=5 and all(x.get(h,{}).get('runs',{}).get(run,{}).get('n')==r['n'] for x in events[-5:]):yield run+' stalled'
  for name,r in q.get(h,{}).get('tasks',{}).items():
   if r.get('exit') not in (None,'0') or (r.get('alive') is False and not r.get('selected')):yield name+' failed or incomplete'
  for name,r in q.get(h,{}).get('validation',{}).items():
   if r.get('exit') not in (None,'0'):yield name+' validation failed'
 if 'Error' in str(e.get('v',{}).get('last')):yield 'V100 validation error'
 biu=root/'final/biu'
 if time.time()-(biu/'heartbeat').stat().st_mtime>540:yield 'BIU submission monitor stale'
 progress=json.loads((biu/'progress.json').read_text())
 if time.time()-progress.get('checked',0)>540:yield 'BIU collection stale'
 for f in biu.glob('*/retrying'):
  if time.time()-f.stat().st_mtime>150:yield 'Check interrupted retry '+f.parent.name
 for f in (root/'final/qualification').glob('*.blocked'):
  if not (biu/(f.name.split('.')[0]+'.staged')).exists():yield 'Validation blocked '+f.stem
 for name,code in q.get('b',{}).get('calibrated',{}).items():
  if code!='0':yield name+' calibration failed '+code
 for jid,job in progress.get('jobs',{}).items():
  live_id=biu/job['claim']/'id'
  if not live_id.exists() or live_id.read_text().strip()!=jid:continue
  if job['state'].split()[0] not in ('COMPLETED','PENDING','RUNNING','CONFIGURING','COMPLETING'):
   yield 'BIU '+jid+' '+job['state']
 for claim in biu.glob('*/status'):
  machine=(claim.parent/'owner').read_text().strip()
  data=json.loads(claim.read_text())
  if data[1] not in ('0','active'):yield machine+' '+claim.parent.name+' failed'
  if data[1]=='active' and time.time()-claim.stat().st_mtime>450:yield machine+' assignment stale'
 for claim in biu.glob('*-[0-9]*'):
  if claim.is_dir() and not (claim/'id').exists() and not (claim/'owner').exists() and time.time()-claim.stat().st_mtime>120:yield 'Reconcile submission '+claim.name
 for label in ('v100','qualify2','collect','biu','drugstage'):
  logfile=root/'final'/(label+'.log')
  if logfile.exists() and time.time()-logfile.stat().st_mtime<300 and 'Traceback' in logfile.read_text()[-1800:]:yield label+' worker error'
while True:
 try:issues=sorted(set(alerts()))
 except Exception as exc:issues=['Health probe '+str(exc)[:100]]
 path=root/'final/health.json'
 try:old=json.loads(path.read_text())['alerts']
 except Exception:old=[]
 if any('sign-in required' in a for a in issues):
  alarm=root/'final/auth-warning'
  if not alarm.exists() or time.time()-alarm.stat().st_mtime>=900:
   alarm.touch()
   subprocess.Popen(['osascript','-e','display alert "SARsmith needs GCP sign-in" message "Run gcloud auth login in Terminal. GPU progress and new dispatches cannot be verified until access returns." as critical buttons {"OK"} default button 1 giving up after 600'])
 if issues!=old:
  with (root/'final/alerts.jsonl').open('a') as f:print(json.dumps([time.time(),issues]),file=f)
  if issues:subprocess.run(['osascript','-e','on run argv','-e','display notification (item 1 of argv) with title "SARsmith action required"','-e','end run','\n'.join(issues)],timeout=20)
 tmp=path.with_suffix('.tmp')
 tmp.write_text(json.dumps(dict(checked=dt.datetime.now().isoformat(),alerts=issues)))
 tmp.replace(path)
 time.sleep(90)
