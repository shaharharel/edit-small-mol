from frozen import *
from adapt_traces_to_panel import adapt
from widened_k_table import extract
import subprocess
O=dest.parent/'audit'
files={}
for arm,pat in [('M2','b/**/runs/M2/*/infer_M2.json'),('M1','b/**/runs/M1/*/infer_M1.json'),('M3','a/**/e2dev_gen/**/infer_M3.json')]:
 docs=[json.load(open(f)) for f in sorted(O.glob(pat))]
 assert len(set(str(d['adapter_checkpoint_ids']) for d in docs))==1
 rows=sum([d['rows'] for d in docs],[])
 ids={r['query_id'] for r in rows}
 assert ids<=set(q) and len(ids)==len(rows)==(256 if arm=='M2' else 381)
 if arm=='M2':(dest/'shared_256.txt').write_text('\n'.join(sorted(ids)))
 files[arm]=dest/(arm+'_rows.json')
 json.dump(dict(rows=rows),files[arm].open('w'))
 if arm!='M2':
  old=json.load(open(B/('e2dev_'+arm.lower())/('PANEL_'+arm+'_E2Dev.json')))['rows']
  print(arm,'Mac shard agreement', {r['query_id']:r['attempts'] for r in rows}=={r['query_id']:r['attempts'] for r in old})
 for policy in ['contract','permissive']:
  name=arm+('_perm' if policy=='permissive' else '')
  path=dest/(name+'.jsonl')
  with path.open('w') as out:
   for r in rows:
    assert len(r['attempts'])==10 and len({a['attempt_index'] for a in r['attempts']})==10
    for a in r['attempts']:
     out.write(json.dumps(dict(query_id=r['query_id'],attempt_index=a['attempt_index'],product_smiles_raw=extract(a,policy)))+'\n')
  streams[name]=str(path)
hs,meta=adapt(sorted(str(f) for f in (B/'e2dev_m0hsy').glob('*__traces.jsonl')))
files['M0-HSY']=dest/'HSY_rows.json'
json.dump(dict(rows=hs),files['M0-HSY'].open('w'))
for name,path in [('mol2mol','mol2mol/predictions.jsonl'),('drugassist','drugassist/e2dev_drugassist_K10.jsonl'),('rules_frequent','rules/predictions_frequent.jsonl'),('rules_random','rules/predictions_random.jsonl')]:
 streams[name]=str(B/('e2dev_'+path))
for mode in ['all','frozen100','M2shared']:
 arms=[]
 for k in ['M2','M3','M0-HSY']:
  if mode=='frozen100' and k=='M2':continue
  arms+=['--arm',k+'='+str(files[k])]
 restrict=[]
 if mode=='frozen100':restrict=['--restrict-to','data/e2dev_reasoning_panel/E2Dev_REASONING_100_v1.json']
 if mode=='M2shared':
  sel=sorted((dest/'shared_256.txt').read_text().splitlines())
  import hashlib
  m=dict(panel_id=mode,query_ids=sel,query_ids_sha256=hashlib.sha256('\n'.join(sel).encode()).hexdigest())
  json.dump(m,(dest/'shared.json').open('w'));restrict=['--restrict-to',str(dest/'shared.json')]
 for scorer in ['reasoning_consistency','reasoning_specificity','structural_strategy_check']:
  options=['--panel',panel] if scorer=='reasoning_consistency' else ['--scoring-panel',panel]+([] if restrict else ['--all-queries'])
  code=subprocess.call([sys.executable,'-B','experiments/covalentformer/v9_3_1/'+scorer+'.py',*options,*restrict,*arms,'--out',str(dest/(mode+'_'+scorer+'.json'))])
  print('DIAG',mode,scorer,code,flush=True)
exp=json.load(open(B/'E2DEV_EXPOSURE_REFERENCE_LEVEL.json'))['per_query']
for pop in ['full_381','shared_256','reasoning_100','small_molecule_353','strict_337','ref_filtered_360','unexposed_360']:
 usepanel=panel
 filt=dest/'shared_256.txt' if pop=='shared_256' else B/'e2dev_populations'/((pop if pop!='unexposed_360' else 'ref_filtered_360')+'.txt')
 if pop=='unexposed_360':
  usepanel=str(dest/'filtered_refs.json')
  json.dump({k:dict(v,direct=[r['reference_canonical'] for r in exp[k]['references'] if not r['exposed']]) for k,v in q.items()},open(usepanel,'w'))
 specs=[]
 for k,path in streams.items():
  if k.startswith('M2') and pop!='shared_256':continue
  specs+=['--arm',k+'='+path]
 args=['--panel',usepanel,'--restrict',str(filt)]+specs
 sys.argv=['gen','--population-name',pop,'--out',str(dest/('all_'+pop+'.json'))]+args
 gen.main()
 if pop!='unexposed_360':
  sys.argv=['rec','--inputs-dir','.', '--panel-name',pop,'--out',str(dest/('all_'+pop+'_dep.json'))]+args
  rec.main()
