"""Israel time from verified optimizer counts. Stop estimate assumes no anchor reset."""
import json,math,datetime as dt
from pathlib import Path
root=Path.home()/'Documents/SARsmith'
def forecast(events,h,name):
 points=[]
 for e in events[-16:]:
  r=e.get(h,{}).get('runs',{}).get(name,{})
  if r.get('n'):points.append((dt.datetime.fromisoformat(e['time']),r))
 if len(points)<2:return
 now,r=points[-1]
 first,old=points[0]
 steps=r['n']-old['n']
 if steps<=0 or not r.get('spe'):return
 rate=(now-first).total_seconds()/steps
 spe=r['spe']
 anchor=r.get('best',0)
 # Active monitors evaluate every ten updates. The actual patience anchor may precede the minimum.
 stop=math.ceil(max(1.5*spe,anchor+spe)/10)*10
 eta=lambda i:(now+dt.timedelta(seconds=max(0,i-r['n'])*rate)).strftime('%H:%M')
 return dict(machine=h,task=name,step=r['n'],epoch=round(r['n']/spe,3),seconds_per_update=round(rate,2),
             aggregate=r.get('agg'),content=r.get('content'),plateau_estimate=eta(stop),maximum=eta(5*spe))
if __name__=='__main__':
 events=[json.loads(s) for s in (root/'campaign0959/events.jsonl').read_text().splitlines()[-20:]]
 for h in 'ab':
  for name,r in events[-1][h].get('runs',{}).items():
   if not r.get('done'):print(forecast(events,h,name))
