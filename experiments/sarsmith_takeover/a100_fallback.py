"""Move never-submitted shards only. An ambiguous remote start keeps its claim."""
import json,sys,subprocess,time,traceback,tarfile,os
from pathlib import Path
from biu_production import registry,root,sha
from forecast import forecast
D=Path(__file__).resolve().parent
def remote(h,cmd,**kwargs):
 return subprocess.run(['gcloud','compute','ssh','ai-gpu-a100'+('-b' if h=='b' else ''),'--zone=us-central1-'+h,'--tunnel-through-iap','--command','cd /mnt/covfout/sarsmith/final1229 && '+cmd],check=True,timeout=100,**kwargs)
def monitor(h):
 for owner in registry.glob('*/owner'):
  if owner.read_text()!='a100-'+h:continue
  claim=owner.parent
  if (claim/'delivered').exists() or (claim/'sealed.tar').exists():continue
  m,i=claim.name.rsplit('-',1)
  lo,hi=json.loads((root/'release'/(m+'.json')).read_text())['shards'][int(i)]
  raw=remote(h,f"""cd {claim.name}; find sealed/{m} -name '*.json' -type f 2>/dev/null|wc -l
if test -s exit;then cat exit;elif kill -0 $(cat pid) 2>/dev/null;then echo active;else echo missing;fi""",capture_output=True,text=True).stdout.split()
  (claim/'status').write_text(json.dumps(raw))
  if raw[1]=='active':return True
  if raw!=[str(hi-lo),'0']:
   (claim/'failed').write_text(json.dumps(raw))
   from resume_local import resume
   if resume(claim,remote,h,raw):return True
   continue
  tmp=claim/'opaque.part'
  with tmp.open('wb') as f:remote(h,f'cd {claim.name} && tar cf - sealed/{m}/*.json',stdout=f)
  tmp.replace(claim/'sealed.tar')
 return False
def tick(h):
 if (root/"baseline2/biu-only").exists():return
 if monitor(h):return
 state=json.loads((root/'queue.json').read_text())
 events=[json.loads(l) for l in (root.parent/'campaign0959/events.jsonl').read_text().splitlines()[-16:]]
 host=events[-1][h]
 if time.time()-state['checked']>330 or state.get(h+'_error'):return
 status=state[h]
 if remote(h,'nvidia-smi --query-compute-apps=pid --format=csv,noheader',capture_output=True,text=True).stdout.strip():return
 if status['free']<4 or not status['staged']:return
 if h=='b' and not all(status['validation'][k].get('exit')=='0' for k in ['M0-Y','M0-HSY','Qwen3-8B','MolOptAgent-7B']):return
 if h=='a' and not (root/'release/M5.json').exists():return
 if 'decision' in state:
  if not all(status['tasks'].get(n,{}).get('selected') for n in state['lanes'][h]):return
 elif h=='a':return
 else:
  # Do not occupy B past the earliest possible production start.
  r=events[-1]['a'].get('runs',{}).get('codex_rank8_0959',{})
  if not r.get('verified') or r.get('done'):return
  f=forecast(events,'a','codex_rank8_0959')
  if not f or (r['best']+r['spe']-r['n'])*f['seconds_per_update']<1500:return
 order=['M5','M3','M1','M0-Y','M0-HSY'] if h=='a' else ['M3','M5','M1','M0-Y','M0-HSY','Qwen3-8B','MolOptAgent-7B']
 for m in order:
  if h=='a' and not (root/'a-selected.ok').exists():continue
  rel=root/'release'/(m+'.json')
  if not rel.exists():continue
  if not (registry/(m+'.staged')).exists() and m not in ('M1','M3','M5'):continue
  r=json.loads(rel.read_text())
  assert r['qualified'] and r['sealed'] and sha(root/'protocol.json')==r['protocol_sha256']
  for i in reversed(range(len(r['shards']))):
   claim=registry/(m+'-'+str(i))
   if claim.exists():continue
   if 'decision' not in state and (r['shards'][i][1]-r['shards'][i][0])*r['validation']['seconds_per_query']>900:continue
   claim.mkdir();(claim/'owner').write_text('a100-'+h)
   with tarfile.open(claim/'input.tar','w') as t:
    for src,key in [(root/'test_XG.jsonl','test_XG.jsonl'),(rel,'release/'+rel.name),(D/'ordered.py','ordered.py'),(D/'validate_chem.py','validate_chem.py'),(D/'validate_lm.py','validate_lm.py'),(D/'lm_budget.py','lm_budget.py')]:t.add(src,arcname=key)
   model='/mnt/covfout/sarsmith'+('_e1' if h=='a' else '')+'/ckpt/OpenDFM__ChemDFM-v2.0-14B'
   script='validate_chem.py'
   if m in ('Qwen3-8B','MolOptAgent-7B'):
    model='/dev/shm/sar1229/'+m
    script='lm_budget.py' if r.get('max_new_tokens') in (384,768,1536) else 'validate_lm.py'
   cmd=f"""set -eu; umask 077; mkdir {claim.name}; cd {claim.name}; tar xf -; ln -s ../selected selected
export SAR_RELEASE={sha(rel)} SAR_SHARD={i} PYTHONPATH=../{'autonomous/' if h=='a' else ''}src SAR_MODEL={model} SAR_TOKEN_LIMIT={r.get('max_new_tokens',0)}
(nohup bash -c 'exec 9>../../codex_gpu.lock; ( flock -n 9 && test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" && $HOME/miniconda3/envs/quris/bin/python -Bu {script} {m} ); echo $? >exit' </dev/null >private.log 2>&1 & echo $! >pid)"""
   with (claim/'input.tar').open('rb') as f:remote(h,cmd,stdin=f)
   print(h,m,i,flush=True)
   return
if __name__=='__main__':
 os.umask(0o077)
 while True:
  for h in 'ab':
   try:tick(h)
   except Exception:traceback.print_exc()
  time.sleep(35)
