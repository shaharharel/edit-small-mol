"""Collect the current validation-only lanes. Never submit benchmark inference here."""
import concurrent.futures,fcntl,json,time,traceback,subprocess
from baseline_refresh import b,root,pull,remote,check
from sarsmith_eval.baselines.lm.parsing import parse_benchmark_product
from sarsmith_eval.scoring.metrics import accept_generated
def summarize(path):
 count=valid=limit=0
 for f in path.glob('*.json'):
  d=json.loads(f.read_bytes());a=d.get('native',d)['attempts']
  assert len(a)==2
  for r in a:
   count+=1;limit+=bool(r['hit_token_limit'])
   valid+=int(accept_generated(parse_benchmark_product(r.get('raw_text',r.get('text')) or '').smiles or '').ok)
 return dict(calls=count,valid=valid,truncated=limit)
def host(h):
 a=h=='a';name='long-'+h+'-v2';remoteout='paired' if a else 'validation/M0-HSY'
 count=pull(h,name,remoteout,name)
 report=summarize(b/name)
 report['queries']=count
 if not a:
  lines=pull(h,'qwen-long-v2','validation/Qwen3-8B','qwen-long-v2')
  report['qwen_queries']=lines
  if count==27:
   orig=check()
   for path in [b/'simple/validation/M0-HSY',b/'expand']:
    for f in path.glob('*.json'):
     if (b/name/f.name).exists():
      for r in json.loads(f.read_bytes())['attempts']:
       orig['truncated']-=bool(r['hit_token_limit'])
       orig['valid']-=int(accept_generated(parse_benchmark_product(r['raw_text'] or '').smiles or '').ok)
   report['combined_truncated']=orig['truncated']+report['truncated']
   report['combined_valid']=orig['valid']+report['valid']
 return report
def tick():
 data={'time':time.time()}
 with concurrent.futures.ThreadPoolExecutor(2) as pool:
  for h,f in [(h,pool.submit(host,h)) for h in 'ab']:
   try:data[h]=f.result()
   except Exception as e:traceback.print_exc();data[h]=dict(error=str(e))
 tmp=b/'watch.tmp';tmp.write_text(json.dumps(data));tmp.replace(b/'watch.json')
 print(data,flush=True)
if __name__=='__main__':
 lock=open(b/'watch.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while True:
  tick();time.sleep(180)
