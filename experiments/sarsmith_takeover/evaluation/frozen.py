import json,sys,glob,collections,functools
from pathlib import Path
from rdkit import RDLogger
import pandas as pd
import e2dev_full_table as gen, paper_level_recovery as rec
from sarsmith_eval.baselines.lm.parsing import parse_generation
RDLogger.DisableLog('rdApp.*')
B=Path('data/baselines')
dest=Path.home()/'Documents/SARsmith/campaign0959/metrics'
dest.mkdir(exist_ok=True)
panel='data/e2dev_panel/E2Dev_scoring_only.json'
q=json.load(open(panel))
papers={r['paper_id'] for r in q.values()}
assign=json.load(open('data/covf_v93_panels_historical/SPLIT_ASSIGNMENT.json'))['assignment']
assert len(q)==381 and all(assign[x]=='validation' for x in papers)
for m in [gen,rec]:
 m.canon=functools.lru_cache(None)(m.canon)
gen.KS=rec.KS
gen.fp=functools.lru_cache(None)(gen.fp)
gen.scaffold=functools.lru_cache(None)(gen.scaffold)
streams={}
traces={}
for f in sorted((B/'e2dev_m0hsy').glob('*__traces.jsonl')):
 for x in map(json.loads,open(f)):
  k=x['query_id'],x['attempt_index']
  assert k not in traces
  traces[k]=x
keys={(a,i) for a in q for i in range(50)}
assert set(traces)==keys
for policy in ['contract','permissive']:
 name='M0-HSY_'+('perm' if policy=='permissive' else policy)
 p=dest/(name+'.jsonl')
 with p.open('w') as out:
  for k,x in sorted(traces.items()):
   prod=(x.get('product_canonical') if x['status']=='ok' else None) if policy=='contract' else parse_generation(x['raw_text'] or '',allow_tier3=True).smiles
   out.write(json.dumps(dict(query_id=k[0],attempt_index=k[1],product_smiles_raw=prod))+'\n')
 streams[name]=str(p)
 y=B/'e2dev_m0y'/('predictions_'+policy+'.jsonl')
 rows=[(r['query_id'],r['attempt_index']) for r in map(json.loads,y.open())]
 assert len(rows)==19050 and set(rows)==keys and all([i for z,i in rows if z==a]==list(range(50)) for a in q)
 streams[name.replace('HSY','Y')]=str(y)
print('streams verified')
paths=[]
for label,path in streams.items():paths.extend(['--arm',label+'='+path])
quar=set(sum(json.load(open('data/covf_v93_panels/QUARANTINE.json'))['quarantined_pair_uids'].values(),[]))
pmap=collections.defaultdict(set)
for f in glob.glob('data/v93_recovered_episodes/*pairs.parquet'):
 a=pd.read_parquet(f,columns=['paper_id','pair_uid','structures_resolved','null_edit','product_smiles'],filters=[('paper_id','in',list(papers))])
 for r in a.itertuples():
  if str(r.structures_resolved)=='1' and str(r.null_edit)=='0' and r.pair_uid not in quar:
   v=rec.canon(r.product_smiles)
   if v:pmap[r.paper_id].add(v)
assert set(pmap)==papers
rec.build_paper_sets=lambda *_:(pmap,dict(validation_papers=len(papers)))
for pop in ['full_381','reasoning_100','small_molecule_353','strict_337','ref_filtered_360','reasoning_100_X_m0hsy66']:
 args=['--panel',panel,'--restrict',str(B/'e2dev_populations'/(pop+'.txt'))]+paths
 sys.argv=['gen','--population-name',pop,'--out',str(dest/(pop+'.json'))]+args
 gen.main()
 sys.argv=['rec','--inputs-dir','.', '--panel-name',pop,'--out',str(dest/(pop+'_dep.json'))]+args
 rec.main()
