"""Each method independently passes the validation-only release checks."""
import json,hashlib,subprocess,sys,math,time,traceback,os,statistics
from pathlib import Path
from biu_production import root,registry,base,driver,sha
from sarsmith_eval.baselines.lm.parsing import parse_benchmark_product as parse_generation
from sarsmith_eval.scoring.metrics import AttemptStream,score_query
from sarsmith_eval.baselines.lm import adapters
from sarsmith_eval.splits.sarsmith12k import validate_campaign
models={'Qwen3-8B':'Qwen__Qwen3-8B-b968826','MolOptAgent-7B':'little1d__MolOptAgent-7B-9873d26','DrugAssist':'DrugAssist'}
for m in ['M0-Y','M0-HSY','M1','M3','M5']:models[m]='ChemDFM-v2.0-14B-b3b1d21'
def get_validation(m,limit=None):
 host='ai-gpu' if m=='DrugAssist' else 'ai-gpu-a100-b'
 zone='c' if m=='DrugAssist' else 'b'
 if m=='M5':host,zone='ai-gpu-a100','a'
 path='sar1229' if m=='DrugAssist' else '/mnt/covfout/sarsmith/final1229'
 if limit:path+=f'/cal-{m}-{limit}'
 cmd=f'cd {path}/validation/{m} && cat *.json'
 data=subprocess.check_output(['gcloud','compute','ssh',host,'--zone=us-central1-'+zone,'--tunnel-through-iap','--command',cmd],timeout=90,text=True)
 decoder=json.JSONDecoder()
 out={}
 while data.strip():
  v,n=decoder.raw_decode(data.lstrip())
  data=data.lstrip()[n:]
  q=v['attempts'][0]['query_id']
  if q in out:raise ValueError('duplicate query')
  out[q]=v
 return out
def check(m,docs):
 limit=next(iter(docs.values())).get('decoding',{}).get('max_new_tokens',0)
 calibrated=m in ('Qwen3-8B','MolOptAgent-7B','DrugAssist') and limit in (384,768,1536)
 source='calibration384.jsonl' if calibrated else 'validation_inputs.jsonl'
 queries={x['query_id']:x for x in map(json.loads,(root/source).open())}
 extended=m=='M0-HSY' and len(docs)==24
 if extended:queries.update({x['query_id']:x for x in map(json.loads,(root/'calibration384.jsonl').open())})
 assert set(queries)==set(docs) and len(queries)==(24 if extended else 16 if calibrated else 8)
 ck={'Qwen3-8B':adapters.QWEN3,'MolOptAgent-7B':adapters.MOLOPT_SINGLE_TURN,'DrugAssist':adapters.DRUGASSIST}.get(m)
 times=[];trunc=0;calls=0;valid=0;peak=0;outputs=set()
 for q,d in docs.items():
  rows=d['attempts']
  k=20 if m in ('M3','M5') else 2
  assert len(rows)==k and all(r['query_id']==q for r in rows)
  if ck:
   assert d['revision']==ck.checkpoint.revision and d['decoding']['do_sample']
  if m in ('M3','M5'):
   assert [r['plan_index'] for r in rows]==list(range(10))*2
   assert len(d['plans'])==10 and d['inputs']
   if m=='M5':assert sum(bool(r['hypothesis_call']) for r in d['plans'])==5
  for r in rows+d.get('plans',[]):
   assert not r.get('backend_error')
   calls+=1;trunc+=bool(r.get('hit_token_limit'))
   h=r.get('hypothesis_call')
   if h:
    assert not h.get('error')
    calls+=1;trunc+=bool(h['truncated'])
  products=[parse_generation(r.get('raw_text') or '',allow_tier3=True).smiles or '' for r in rows]
  outputs.update(products)
  score=score_query(AttemptStream(q,queries[q]['parent_smiles'],products),{},k)
  valid+=score.n_valid
  peak=max(peak,d['peak'])
  times.append(d['seconds']*20/k)
 assert valid and len(outputs)>1 and trunc/calls<=.01 and 0<peak<44*2**30
 # Bound a shard to 2h at the slowest validation query, allowing startup and transfer costs.
 size=min(520,math.floor(7200/max(times)))
 assert size>=1
 return dict(model=m,max_new_tokens=limit,model_directory=models[m],qualified=True,sealed=True,
     validation={"valid":valid,"calls":calls,"truncated":trunc,"peak":peak,"seconds_per_query":statistics.median(times)},
     shards=[[i,min(i+size,520)] for i in range(0,520,size)])
def stage(m,r):
 import fcntl
 with (registry/(m+'.stage.lock')).open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return
  if not (registry/(m+'.staged')).exists():stage_locked(m,r)
def stage_locked(m,r):
 protocol=root/'protocol.json'
 if not protocol.exists():return
 cfg=json.loads(protocol.read_text())
 if cfg.get('protocol')!='frozen' or not cfg.get('exposure_verified') or not cfg.get('integrity_review_passed'):return
 validate_campaign(cfg)
 if not all(sha(Path(k))==v for k,v in cfg['code_hashes'].items()):raise ValueError('code drift')
 from sarsmith_eval.splits.sarsmith12k import validate_method_release
 r['identity']=sha(root/'qualification'/(m+'.evidence'))
 if m in ('M1','M3','M5'):
  state=json.loads((root/'queue.json').read_text())
  keys={'M1':['M1'],'M3':['M3-R','M3-M'],'M5':['M5-H','M5-S','M3-M']}[m]
  evidence=json.loads((root/'qualification'/(m+'.evidence')).read_text())
  assert check(m,evidence)=={k:v for k,v in r.items() if k!='identity'}
  selected={}
  for key in keys:
   t=state['a' if key in state['lanes']['a'] else 'b']['tasks'][key]
   arm='P-H' if key=='M5-H' else key
   assert t['exit']=='0' and not t['skips'] and t['selected']
   assert sha(root/'selected'/arm/'adapter_model.safetensors')==t['sha256']
   assert all(Path(v['adapters'][arm]).name==arm for v in evidence.values())
   selected[arm]=t['sha256']
  if m=='M5':assert state['M5-M']['contract']['weights']==selected['M3-M']
  locked=root/(m+'.selection.json')
  doc=dict(weights=selected,model=m,validation=r['identity'],protocol=sha(protocol))
  if locked.exists():assert json.loads(locked.read_text())==doc
  else:locked.write_text(json.dumps(doc,sort_keys=True))
  r['selection_locked']=sha(locked)
  r['weights']=selected
 validate_method_release(cfg,m,r)
 r.update(protocol_frozen=True,protocol_sha256=sha(protocol))
 rel=root/'release';rel.mkdir(exist_ok=True)
 f=rel/(m+'.json')
 if f.exists():assert json.loads(f.read_text())==r
 else:
  tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(r));tmp.replace(f)
 wd=base+'/biu-experiments/sar12_'+m+'_'+sha(f)[:12]
 host='harelsh2@slurm-login.lnx.biu.ac.il'
 paths=['src/sarsmith_eval','src/sarsmith_model']+['experiments/sarsmith_takeover/'+n+'.py' for n in ('ordered','validate_lm','validate_chem')]
 cmd=['tar','czf','-','--exclude=__pycache__',*paths,'-C',str(root),'test_XG.jsonl','release/'+f.name]

 if r.get('max_new_tokens') in (384,768,1536):
  cmd[cmd.index('-C'):cmd.index('-C')]=['experiments/sarsmith_takeover/lm_budget.py']
 with subprocess.Popen(cmd,stdout=subprocess.PIPE,env=dict(os.environ,COPYFILE_DISABLE='1')) as tar:
  subprocess.run(['ssh','-oBatchMode=yes',host,f'umask 077; mkdir -p {wd} && cd {wd} && tar xzf - && test -s test_XG.jsonl'],stdin=tar.stdout,timeout=1200,check=True)
  assert tar.wait()==0
 if m in ('M1','M3','M5'):
  subprocess.run(['ssh','-oBatchMode=yes','-oConnectTimeout=10',host,'umask 077; mkdir -p '+wd+'/selected'],check=True,timeout=40)
  for k,digest in selected.items():
   subprocess.run(['rsync','-rt','--partial','--partial-dir=.partial','--bwlimit=4500','-e','ssh -oBatchMode=yes -oConnectTimeout=10 -oServerAliveInterval=15',str(root/'selected'/k),host+':'+wd+'/selected/'],check=True,timeout=1800)
   subprocess.run(['ssh','-oBatchMode=yes','-oConnectTimeout=10',host,f'cd {wd}/selected/{k} && test -s adapter_config.json && echo "{digest}  adapter_model.safetensors" | sha256sum -c -'],check=True,timeout=150)
 (registry/(m+'.staged')).write_text(wd)
def selection(state,out):
 protocol=root/'protocol.json'
 if not protocol.exists() or (root/'selection_locked.json').exists():return
 if not all((out/(m+'.json')).exists() for m in ['M1','M3','M5']):return
 weights={}
 for host,tasks in state['lanes'].items():
  for task in tasks:
   selected=state[host]['tasks'][task]
   key='P-H' if task=='M5-H' else task
   if selected.get('exit')!='0' or selected.get('skips')!=0:return
   assert sha(root/'selected'/key/'adapter_model.safetensors')==selected['sha256']
   weights[task]=selected['sha256']
 assert state['M5-M']['contract']['weights']==weights['M3-M']
 weights['M5-M']=weights['M3-M']
 for m in ['M1','M3','M5']:
  proof=json.loads((out/(m+'.evidence')).read_text())
  assert check(m,proof)['qualified']
 doc=dict(protocol_sha256=sha(protocol),weights=weights,verified_architectures=['M1','M3','M5'],decision=state['decision'])
 tmp=root/'selection_locked.tmp'
 tmp.write_text(json.dumps(doc,indent=2));tmp.replace(root/'selection_locked.json')
def main():
 out=root/'qualification';out.mkdir(exist_ok=True)
 while True:
  try:
   state=json.loads((root/'queue.json').read_text())
   report=json.loads((root.parent/'campaign0959/events.jsonl').read_text().splitlines()[-1])
   try:selection(state,out)
   except Exception:traceback.print_exc()
   for m in ['M3','M1','M5']+[x for x in models if x not in ('M3','M1','M5')]:
    if (registry/(m+'.staged')).exists():continue
    try:
     if m=='DrugAssist':
      if report.get('v',{}).get('queries')!=8:continue
     elif state.get('a' if m=='M5' else 'b',{}).get('validation',{}).get(m,{}).get('exit')!='0':continue
     dest=out/(m+'.json')
     if not dest.exists():
      limit={'M0-HSY':'extended','Qwen3-8B':1536,'MolOptAgent-7B':1536}.get(m)
      if limit:
       if state['b'].get('calibrated',{}).get(f'{m}-{limit}')!='0':continue
      if (out/f'{m}.{limit}.blocked').exists():continue
      data=get_validation(m,limit)
      if limit=='extended':
       initial=json.loads((out/'M0-HSY.initial.evidence').read_text())
       assert len(data)==16 and len(initial)==8 and not data.keys()&initial.keys()
       data.update(initial)
      if limit and len(data) in (16,24):
       (out/f'{m}.{limit}.evidence').write_text(json.dumps(data))
       hits=sum(bool(a['hit_token_limit']) for row in data.values() for a in row['attempts'])
       if hits:
        (out/f'{m}.{limit}.blocked').write_text(json.dumps(dict(truncated=hits,calls=2*len(data))))
        continue
      (out/(m+'.evidence')).write_text(json.dumps(data))
      dest.write_text(json.dumps(check(m,data)))
     import threading
     if not any(t.name=='staging-'+m for t in threading.enumerate()):
      threading.Thread(target=stage,args=(m,json.loads(dest.read_text())),name='staging-'+m).start()
    except Exception:print(m,flush=True);traceback.print_exc()
  except Exception:traceback.print_exc()
  time.sleep(120)
if __name__=='__main__':main()
