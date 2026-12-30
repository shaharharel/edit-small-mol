"""Single-method, versioned validation gate using the existing Slurm dispatcher."""
import time,subprocess,statistics,os,hashlib,json,math,fcntl,traceback
from baseline_refresh import b,root,work,host,check,ssh
from biu_production import registry,sha,base,D
from sarsmith_eval.splits.sarsmith12k import validate_method_release
from sarsmith_eval.baselines.lm.parsing import parse_benchmark_product
from sarsmith_eval.scoring.metrics import accept_generated
m='M0-HSY'
def stage():
 report=check()
 print(time.ctime(),report,flush=True)
 if report['queries']!=308:return False
 assert report['calls']==616 and report['truncated']/616<=.01 and report['valid']>0
 if not (b/'parity').exists() or len(list((b/'parity').glob('*.json')))!=16:return False
 if ssh(f'cd {work} && cat parity.done')!='ok':return False
 docs={f.stem:json.loads(f.read_bytes()) for p in [b/'simple/validation/M0-HSY',b/'expand'] for f in p.glob('*.json')}
 assert len(docs)==308 and len({x['raw_text'] for d in docs.values() for x in d['attempts']})>1
 parity=[];times=[];valid=0
 for f in sorted((b/'parity').glob('*.json')):
  bi=json.loads(f.read_bytes());gc=docs[f.stem];assert bi['decode']==gc['decode'] and bi['adapters']=={} and len(bi['attempts'])==2
  assert 0<bi['peak']<44*2**30
  times.append(bi['seconds']*10)
  for a,c in zip(bi['attempts'],gc['attempts']):
   assert all(a[k]==c[k] for k in ['prompt','query_id','attempt_index','seed','method_id']) and not a['backend_error']
   assert a['checkpoint'].endswith('b3b1d21+frozen') and not a['hit_token_limit']
   valid+=int(accept_generated(parse_benchmark_product(a['raw_text']).smiles or '').ok)
   parity.append(a['raw_text']==c['raw_text'])
 assert valid and all(parity),('review numerical parity',sum(parity),len(parity))
 cfg=json.loads((root/'protocol.json').read_text())
 assert (root/'selection_locked.json').exists() and not (root/'sealed'/m).exists()
 path=b/'simple/simple.py'
 code=path.read_text().replace("assert name=='M0-HSY' and not os.environ.get('SAR_SHARD')","assert name=='M0-HSY' and os.environ.get('SAR_SHARD') is not None")
 code=code.replace("condition_id='validation'","condition_id='autonomous'")
 code=code.replace(' tmp=dest.with_suffix',""" import re
 for a in result['attempts']:
  text=a.get('raw_text') or ''
  match=re.search(r'(?ims)^hypothesis:\\s*(.+?)\\s*^strategy:\\s*([^\\n]+)',text)
  if match:a.update(generated_hypothesis=match[1].strip(),generated_strategy=match[2].strip())
 result['protocol']='frozen-lines-v1'
 tmp=dest.with_suffix""")
 compile(code,'validate_chem.py','exec')
 runner=b/'validate_chem.py';runner.write_text(code)
 size=max(1,int(7200/max(max(times),10*max(d['seconds'] for d in docs.values()))))
 report.update(parity_identical=sum(parity),parity_job=(b/'parity.id').read_text().strip(),biu_median_seconds_20=statistics.median(times))
 evidence=b/'lines-validation.json';evidence.write_text(json.dumps(docs,sort_keys=True))
 release=dict(model=m,identity=sha(evidence),qualified=True,sealed=True,protocol_frozen=True,protocol_sha256=sha(root/'protocol.json'),model_directory='ChemDFM-v2.0-14B-b3b1d21',prompt_version='frozen-lines-v1',validation=report,max_new_tokens=768,runner=sha(runner),source=sha(path),shards=[[i,min(520,i+size)] for i in range(0,520,size)])
 validate_method_release(cfg,m,release)
 rel=root/'release/M0-HSY.json'
 tmp=b/'M0-HSY.release';tmp.write_text(json.dumps(release,sort_keys=True))
 if rel.exists():assert rel.read_bytes()==tmp.read_bytes()
 else:os.link(tmp,rel)
 wd=base+'/biu-experiments/sar12_'+m+'_'+sha(rel)[:12]
 assert not (registry/(m+'.staged')).exists()
 assert ssh(f'test $(df -Pk {base}|tail -1|awk \'{{print $4}}\') -gt 20971520 && echo ok')=='ok'
 # Same package as qualification, with only the validated renderer for production.
 script='experiments/sarsmith_takeover'
 cmd=['tar','czf','-','--exclude=__pycache__','src/sarsmith_eval','src/sarsmith_model',script+'/ordered.py','-C',str(root),'release/'+rel.name,'test_XG.jsonl','-C',str(b),'validate_chem.py']
 with subprocess.Popen(cmd,stdout=subprocess.PIPE,env=dict(os.environ,COPYFILE_DISABLE='1')) as t:
  subprocess.run(['ssh','-oBatchMode=yes',host,f'umask 077; mkdir -p {wd} && cd {wd} && test ! -e sealed && tar xzf - && cp validate_chem.py {script}/ && echo "{sha(runner)}  {script}/validate_chem.py" |sha256sum -c -'],stdin=t.stdout,check=True)
  assert t.wait()==0
 marker=registry/(m+'.staged');tmp=marker.with_suffix('.ready');tmp.write_text(wd);tmp.replace(marker)
 return True
if __name__=='__main__':
 lock=open(b/'hsy-gate.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while not (registry/(m+'.staged')).exists():
  try:
   if stage():break
  except (subprocess.SubprocessError,OSError):traceback.print_exc()
  except AssertionError as err:
   (b/'hsy-blocked').write_text(str(err) or 'scientific gate failed');raise
  time.sleep(120)
