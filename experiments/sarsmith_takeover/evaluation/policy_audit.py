from retrospective import *
from sarsmith_eval.scoring.attribution import hits_by_attribution,locate
from sarsmith_eval.baselines.lm.parsing import parse_generation
import re
cache()
streams,_=inputs()
tiers=[];trunc=[];identity=[];budgets=[]
for arm,pat in [('M1','b/**/runs/M1/*/infer_M1.json'),('M2','b/**/runs/M2/*/infer_M2.json'),('M3','a/**/e2dev_gen/**/infer_M3.json')]:
 for f in sorted(O.glob(pat)):
  d=load(f);t=d['truncated_by_our_token_budget']
  trunc.append([arm,f.parent.name,d['n_queries'],d['budget_k'],t['attempts_scheduled'],t['products_truncated'],t['products_truncated_and_unparseable'],t['plans_truncated'],t['abort'],d['max_new_tokens'],str(d['adapter_checkpoint_ids']),sha(f)])
refs={q:set(map(gen.canon,v['direct']))-{gen.canon(v['parent_smiles'])} for q,v in Q.items()}
for arm in ('M0-Y','M0-HSY','M1','M2','M3','drugassist'):
 print(arm,flush=True);rows=[];run=[]
 if arm in ('M0-Y','M0-HSY','drugassist'):
  fs=sorted((H/'SARsmith_artifacts_20261227/biu_shards_all').glob('*'+arm+'*traces*')) if arm!='drugassist' else [files[arm]]
  for f in fs:
   t=list(map(json.loads,f.open()))
   assert len({x['method_id'] for x in t})==1 and len({x['checkpoint'] for x in t})==1
   identity.append([arm,f.name,len(t),t[0]['method_id'],t[0]['checkpoint'],sha(f)])
   rows.extend(t)
 else:
  rows=[dict(x,query_id=r['query_id']) for r in load(M/(arm+'_rows.json'))['rows'] for x in r['attempts']]
 seen=set()
 for a in rows:
  q=a['query_id'];j=a['attempt_index'];text=a['raw_text'] or ''
  assert (q,j) not in seen
  seen.add((q,j))
  parsed=parse_generation(text,allow_tier3=True)
  assert gen.canon(parsed.smiles)==gen.canon(streams[arm+('_perm' if arm!='drugassist' else '')][q][j]),(arm,j)
  if a.get('runtime') is not None:run.append(float(a['runtime']))
  a['smiles_raw']=parsed.smiles_raw;a['tier']=parsed.tier;a['place']=locate(text,parsed.smiles_raw) if parsed.smiles_raw else None
  a['format']=bool(re.search(r'<product>.+?</product>',text,re.I|re.S)) if arm!='drugassist' else bool(re.search(r'PRODUCT\s*:',text,re.I))
 if run:budgets.append([arm,len(run),statistics.mean(run),statistics.median(run),10400*statistics.mean(run)/3600])
 for label,ids in [('available',{a['query_id'] for a in rows}),('shared',shared)]:
  for k in [1,5,10,20,50]:
   if k>len(rows)/len({x['query_id'] for x in rows}):continue
   z=[a for a in rows if a['query_id'] in ids and a['attempt_index']<k]
   r=hits_by_attribution(z,refs)
   counts=collections.Counter(a['tier'] for a in z)
   tiers.append(dict(Arm=arm,Scope=label,K=k,N=len(ids),Attempts=len(z),FormatMarker=sum(a['format'] for a in z),AnyHit=r['hit_queries_any_block'],ProductBlock=r['hit_queries_product_block'],OnlyReasoning=r['n_only_from_reasoning'],**counts))
json.dump([tiers,trunc,identity,budgets],(M/'policy_audit.json').open('w'))
