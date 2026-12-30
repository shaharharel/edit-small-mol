"""One local status notification and human-readable table per Israel-time hour."""
import json,datetime as dt,subprocess,time
from pathlib import Path
from forecast import forecast
root=Path.home()/'Documents/SARsmith'
d=root/'campaign0959'
final=root/'final'
def read(p):
 return json.loads(p.read_text()) if p.exists() else {}
def sample(c):
 files=[f for f in (c/'status',c/'probe') if f.exists()]
 if not files:return None
 return max(files,key=lambda f:f.stat().st_mtime)
def status():
 events=[json.loads(x) for x in (d/'events.jsonl').read_text().splitlines()[-20:]]
 e=events[-1]
 q=read(final/'queue.json')
 rows=[]
 for h in 'ab':
  host=e.get(h,{})
  lane=q['lanes'][h]
  tasks=q.get(h,{}).get('tasks',{})
  pending=[n for n in lane if not tasks.get(n,{}).get('selected')]
  name='A100-'+h.upper()
  if 'error' in host:
   rows.append([name,host['error'],'unknown','','','']);continue
  for n,r in host['runs'].items():
   if r.get('done'):continue
   f=forecast(events,h,n) or {}
   rows.append([name,n if host['gpu'] else 'Check '+n,str(r.get('n'))+' updates',r.get('agg'),str(f.get('plateau_estimate'))+' / '+str(f.get('maximum')),', '.join(pending[:2])])
  for n,r in tasks.items():
   if not r.get('selected'):rows.append([name,n,r.get('steps'),r.get('loss'),r.get('exit','pending'),', '.join(pending[1:3])])
  for n,v in q.get(h,{}).get('validation',{}).items():
   if v['claimed'] and v['exit'] is None:rows.append([name,n+' validation',str(v['count'])+'/8','','',', '.join(pending[:2])])
  for owner in (final/'biu').glob('*/owner'):
   c=owner.parent
   if owner.read_text().strip()!='a100-'+h or (c/'delivered').exists() or not sample(c):continue
   method,idx=c.name.rsplit('-',1)
   lo,hi=read(final/'release'/(method+'.json'))['shards'][int(idx)]
   count,code=read(sample(c))
   if time.time()-sample(c).stat().st_mtime>400:code='stale'
   rows.append([name,method+' shard '+idx+' '+code,f'{count}/{hi-lo}','','',''])
  if not any(row[0]==name for row in rows):rows.append([name,'Check queue' if not host['gpu'] else 'GPU occupied','','','',', '.join(pending[:2])])
 v=e.get('v',{})
 claims=list((final/'biu').glob('DrugAssist-*/status'))
 done=sum(int(read(f)[0]) for f in claims)
 rows.append(['V100',v.get('error') or ('DrugAssist' if v.get('gpu') else 'Check process'),str(done)+' queries','','','DrugAssist'])
 biu=read(final/'biu/progress.json')
 from collections import Counter
 rows.append(['BIU',e.get('biu',{}).get('error') or str(dict(Counter(x['state'] for x in biu.get('jobs',{}).values()))),str(biu.get('progress',{})),'','','Qualified shards'])
 for n in ('frequent','random','Mol2Mol'):
  rows.append(['CPU',n,str(len(list((final/'sealed'/n).glob('*.json'))))+'/520','sealed','',''])
 totals=[];pace=[]
 for model in ('M3','M5','M1','DrugAssist','M0-Y'):
  delivered=biu.get('progress',{}).get(model,0)
  local=active=0;stale=False
  starts=[]
  for c in (final/'biu').glob(model+'-*'):
   f=sample(c)
   if not f:continue
   count,code=read(f)
   if code in ('active','missing') and (code=='missing' or time.time()-f.stat().st_mtime>450):stale=True
   if not (c/'owner').exists():continue
   local+=int(count)
   starts.append((c/'owner').stat().st_mtime)
   if not (c/'sealed.tar').exists() and not (c/'delivered').exists():active+=int(count)
  total=max(local,delivered+active)
  totals.append(f'{model} {total}/520'+(' (last verified)' if stale else ''))
  if model in ('M3','M5') and starts and local and active and not stale and total<520:
   rate=3600*local/max(1,time.time()-min(starts))
   eta=dt.datetime.now()+dt.timedelta(hours=(520-total)/rate)
   pace.append(f"{model}   {rate:.1f} queries/hour   ·   {eta:%d %b %H:%M}")
 alerts=read(final/'health.json').get('alerts',[])
 if (dt.datetime.now()-dt.datetime.fromisoformat(e['time'])).total_seconds()>420:alerts.append('Telemetry stale')
 text='Israel time '+e['time']+'\n\n'+' · '.join(totals)+'\n\n| Machine | Task | Progress | Best | Plateau / max | Next |\n|---|---|---|---|---|---|\n'
 text+='\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)+'\n'+'\n'.join(alerts)
 if pace:text+='\n\nProjection at observed GCP pace, including idle time. Assumes remaining queries are available to GCP. Israel time.\n\n'+'\n\n'.join(pace)+'\n'
 return text,' · '.join(totals[:3])+' · '+str(len(alerts))+' alerts'
def notify(brief):
 proc=subprocess.run(['osascript','-e','on run argv','-e','display notification (item 1 of argv) with title "SARsmith · hourly"','-e','end run',brief],timeout=20,capture_output=True,text=True)
 with (final/'notification-receipts.jsonl').open('a') as f:
  print(json.dumps(dict(at=dt.datetime.now().isoformat(),message=brief,exit=proc.returncode,error=proc.stderr)),file=f)
 proc.check_returncode()
if __name__=='__main__':
 while True:
  try:
   now=dt.datetime.now()
   file=d/now.strftime('status-%Y%m%d-%H00.md')
   live=d.parent/'Latest SARsmith status.md'
   if not live.exists() or time.time()-live.stat().st_mtime>=90:
    report,_=status()
    tmp=live.with_suffix('.tmp')
    tmp.write_text(report)
    tmp.replace(live)
  except Exception as exc:print(exc,flush=True)
  time.sleep(15)
