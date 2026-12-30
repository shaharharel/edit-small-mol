from retrospective import *
from sarsmith_eval.baselines.lm.parsing import parse_generation
cache()
a,_=inputs()
for k in ['M0-Y_perm','drugassist']:
 fs=sorted((H/'SARsmith_artifacts_20261227/biu_shards_all').glob('*M0-Y*traces*')) if k.startswith('M0') else [files[k]]
 ct=collections.Counter()
 with (M/(k+'_sym.jsonl')).open('w') as out:
  for f in fs:
   for x in map(json.loads,f.open()):
    q=x['query_id'];i=x['attempt_index']
    y=gen.canon(parse_generation(x['raw_text'] or '',allow_tier3=True).smiles)
    old=gen.canon(a[k][q][i])
    ct[(bool(old),bool(y),old==y)]+=1
    print(json.dumps(dict(query_id=q,attempt_index=i,product_smiles_raw=y)),file=out)
 print(k,ct)
