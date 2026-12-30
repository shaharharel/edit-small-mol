from pathlib import Path
import csv,json,hashlib,re,datetime
from collections import defaultdict
H=Path.home()/'Documents'
C=H/'SARsmith/campaign0959'
O=C/'audit'
M=C/'metrics'
R=H/'SARsmith/Research_20261228'
B=Path('data/baselines')
D=Path(__file__).parent
def sha(p):
 with p.open('rb') as f:
  h=hashlib.sha256()
  for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
  return h.hexdigest()
def write(name,rows):
 with (R/(name+'.csv')).open('w',newline='') as f:csv.writer(f).writerows(rows)
def build():
 reg=[['Location','Experiment','Artifact','Queries or steps','K','Best or adapter','Evaluation','Gap or qualification']]
 inv=[['Location','Bytes','Path']]
 copies=[['Remote','BIU SHA256','Mac copy','Status']]
 paths=defaultdict(list)
 for h in ['a','b','biu']:
  for line in (O/(h+'.tsv')).read_text().splitlines():
   n,p=line.split('\t',1)
   if h=='biu' and not p.startswith(('runs/','adapters/','logs/','slurm_logs/')):continue
   if re.search('(^|/)(test|sealed)(/|_)',p,re.I):continue
   paths[h].append(p)
   inv.append([h,int(n),p])
  for f in sorted((O/h).rglob('early_stopping.json')):
   d=json.loads(f.read_text());hist=[r for r in d.get('history',[]) if r.get('is_trained')]
   best=min(hist,key=lambda x:x['value'],default={})
   target=d.get('restore_target') or d.get('best_ckpt') or ''
   weights=sum(target.rstrip('/')+'/' in p and p.endswith('safetensors') for p in paths[h]) if target else 0
   reg.append([h,f.parent.name,str(f.parent.relative_to(O/h)),len((f.parent/'train_log.jsonl').read_text().splitlines()) if (f.parent/'train_log.jsonl').exists() else '',None,target,best.get('value'),str(d.get('stopped_reason'))+' | '+(str(weights)+' weight files' if weights else 'verify retention')])
  for f in sorted((O/h).rglob('infer_*.json')):
   d=json.loads(f.read_text());rows=d.get('rows',[])
   ids={r.get('query_id') for r in rows}
   e2='e2dev' in str(f).lower() or '/sarsmith/runs/M' in str(f)
   reg.append([h,f.stem,str(f.relative_to(O/h)),len(ids),str(sorted({len(r.get('attempts',[])) for r in rows})),str(d.get('adapter_checkpoint_ids')),'E2 reconstruction' if e2 else 'E1 archive or probe','Check panel before pooling'])
 local=H/'SARsmith_artifacts_20261227/biu_shards_all'
 for line in (O/'biu_sha').read_text().splitlines():
  digest,p=line.split(None,1);folder,file=p.split('/')[-2:]
  name='run_id.predictions.jsonl' if file.endswith('.predictions.jsonl') else file
  f=local/(folder+'__'+name)
  if not f.exists():f=O/'biu'/p
  copies.append([p,digest,str(f),'missing' if not f.exists() else 'match' if sha(f)==digest else 'different'])
 for folder in [B,Path('data/e2dev_reasoning_panel'),*H.glob('SARsmith*2026122[67]')]:
  for f in sorted(folder.rglob('*')):
   if f.is_file() and f.suffix in ('.json','.jsonl','.safetensors','.pt','.log','.txt','.tsv','.csv') and not re.search('test|sealed|packet',str(f),re.I):inv.append(['Mac',f.stat().st_size,str(f)])
 for arm,k,n,note in [('M0-Y',50,381,'12 shards'),('M0-HSY',50,381,'12 shards | replaces partial permissive'),('M1',10,381,'step 27'),('M3',10,381,'step 54'),('M2',10,256,'step 54 | missing 08–11, 125 queries')]:
  reg.append([{'M1':'b','M2':'b','M3':'a'}.get(arm,'biu'),arm,'E2Dev',n,k,note,'contract + permissive','paired subset only' if n<381 else 'complete'])
 v=H/'SARsmith_artifacts_20261227/v100_drugassist/e2dev_drugassist_K10.jsonl'
 reg.append(['V100 archive','DrugAssist',str(v),None,10,None,'E2Dev','identical Mac SHA' if v.exists() and sha(v)==sha(B/'e2dev_drugassist/e2dev_drugassist_K10.jsonl') else 'verify copy'])
 sl=[['ID','Job','State','Exit','Elapsed','Start','End','Partition','Node','Directory','Evidence']]
 for row in csv.reader([* (O/'slurm.psv').open(), *(O/'extra.psv').open()],delimiter='|'):
  if not row:continue
  j,arm,state=row[:3];note='unmapped'
  if arm.startswith('e2dev_k50') and '_' in j:
   key=arm+'_shard%02d'%int(j.split('_')[1])
   note=key+' | '+str(sum(key in r[0] and r[-1]=='match' for r in copies))+' matching files'
  elif state=='COMPLETED' and 'sec5' in arm:note=', '.join(p.name for p in (O/'biu/runs').glob(arm+'*'))
  elif j in ['41842508','41842701']:note='guard exit 87'
  elif j=='41850137':note='missing run directory'
  elif j=='41812367':note='reused sparse command path | see 41812043'
  elif arm.startswith('sar_'):note='see live campaign'
  sl.append(row[:10]+[note])
 for name,rows in [('registry',reg),('inventory',inv),('transfers',copies),('slurm',sl)]:
  write(name,rows);print(name,len(rows)-1)
if __name__=='__main__':build()
