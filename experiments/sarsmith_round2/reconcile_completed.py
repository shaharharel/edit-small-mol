"""Reconcile training without depending on liveness of original hosts."""
from pathlib import Path
import json,sys,subprocess,pandas as pd
root=Path(sys.argv[1])
x=root/'expansion17'
reg=pd.read_csv(x/'registry.csv').set_index('arm')
prev=pd.read_csv(root/'strict-v1/comparison.csv').set_index('arm')
for a,t in prev.iterrows():
 if a in reg.index:
  reg.loc[a,['training','step','best_step','best_query_Y']]=['complete',t['last'],t['best'],t['loss']]
for a in ['C2','D3','D2','C1','D4']:
 r='/private/chechik-lab/harelsh2/wave_1231/expansion17/'+a.lower()+'-r1/production/'+a
 def fetch(cmd):
  return subprocess.check_output(['ssh','-oBatchMode=yes','harelsh2@slurm-login.lnx.biu.ac.il','cd '+r+' && '+cmd],timeout=90)
 receipt=fetch('if test -s complete.json;then cat complete.json;fi')
 log=fetch('cat events.jsonl')
 events=[json.loads(line) for line in log.splitlines() if line.endswith(b'}')]
 b=[e for e in events if e['event']=='best'][-1]
 step=max(e.get('step',0) for e in events)
 if receipt:
  done=json.loads(receipt)
  assert step==done['step'] and done['checkpoint']==b['sha256']
  (x/(a+'.confirmed.json')).write_bytes(receipt)
 tmp=x/(a+'.reconciled.tmp')
 tmp.write_bytes(log);tmp.replace(x/(a+'.production.jsonl'))
 state='complete' if receipt else fetch("squeue -hj "+str(int(reg.loc[a,'training_job']))+" -o '%T'").decode().strip() or 'unknown'
 reg.loc[a,['training','step','best_step','best_query_Y']]=[state,step,b['step'],b['score']]
 print(a,state,step,b['step'],b['score'],flush=True)
reg.to_csv(x/'reconciled.csv')
