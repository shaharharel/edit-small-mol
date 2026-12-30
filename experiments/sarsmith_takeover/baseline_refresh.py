"""Reconcile validation snapshots. Preserve every immutable GCP and BIU document."""
import json,time,subprocess,traceback,fcntl,sys,tarfile,io,hashlib,concurrent.futures
from pathlib import Path
from a100_fallback import remote
from biu_production import root,ssh,base
from sarsmith_eval.baselines.lm.parsing import parse_benchmark_product
from sarsmith_eval.scoring.metrics import accept_generated
b=root/'baseline2'
host='harelsh2@slurm-login.lnx.biu.ac.il'
work=base+'/biu-experiments/hsy_lines_validation_1230'
def pull(h,wd,source,dest):
 path=b/dest;path.mkdir(exist_ok=True)
 cmd=f'cd {wd} && if test -d {source};then tar cf - -C {source} .;fi'
 if h=='biu':raw=subprocess.check_output(['ssh','-oBatchMode=yes',host,cmd],timeout=90)
 else:raw=remote(h,cmd,stdout=subprocess.PIPE).stdout
 if raw:
  with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
   for m in tf:
    if not m.isfile() or not m.name.endswith('.json'):continue
    f=path/Path(m.name).name
    data=tf.extractfile(m).read();json.loads(data)
    if f.exists():assert f.read_bytes()==data
    else:
     tmp=f.with_suffix('.tmp');tmp.write_bytes(data);tmp.replace(f)
 return len(list(path.glob('*.json')))
def check():
 docs={}
 for folder in [b/'simple/validation/M0-HSY',b/'current/validation/M0-HSY',b/'expand']:
  for f in folder.glob('*.json'):
   d=json.loads(f.read_bytes());assert docs.setdefault(f.stem,d)==d
 inputs={x['query_id']:x for x in map(json.loads,open(root/'validation_XG.jsonl'))}
 assert set(docs)<=set(inputs)
 valid=trunc=hs=0;seconds=0
 for q,d in docs.items():
  assert len(d['attempts'])==2 and d['decode']=='cc504420e4653bf9' and not d['adapters']
  seconds+=d['seconds']
  for i,x in enumerate(d['attempts']):
   assert x['query_id']==q and x['attempt_index']==i and not x['backend_error']
   assert all(inputs[q][k] in x['prompt'] for k in ['parent_smiles','goal_text'])
   t=x['raw_text'] or ''
   valid+=int(accept_generated(parse_benchmark_product(t).smiles or '').ok)
   trunc+=int(x['hit_token_limit']);hs+=int('Hypothesis:' in t and 'Strategy:' in t)
 return dict(queries=len(docs),calls=len(docs)*2,valid=valid,truncated=trunc,labels=hs,seconds=seconds)
def tick():
 jobs=[('a','lane-a-01','factor','factor'),('b','lane-b-expand','validation/M0-HSY','expand'),('b','lane-qwen-01','validation/Qwen3-8B','qwen'),('biu',work,'validation/M0-HSY','parity')]
 out={}
 with concurrent.futures.ThreadPoolExecutor(4) as pool:
  futures={j[-1]:pool.submit(pull,*j) for j in jobs}
  for key,f in futures.items():
   try:out[key]=f.result()
   except Exception as e:out[key]=str(e)
 out['validation']=check()
 out['time']=time.time();print(json.dumps(out),flush=True)
 tmp=b/'refresh.tmp';tmp.write_text(json.dumps(out));tmp.replace(b/'refresh.json')
if __name__=='__main__':
 lock=open(b/'refresh.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while True:
  try:tick()
  except Exception:traceback.print_exc()
  time.sleep(180)
