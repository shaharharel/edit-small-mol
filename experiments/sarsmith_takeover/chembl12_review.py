"""Conservative document-scoped candidate retrieval. No production target release."""
from pathlib import Path
import re,json,collections,pandas as pd
from w2_measurement_validation import endpoint_type,to_nm,fold_difference
b=Path.home()/'Documents/SARsmith/final/baseline2'
d=pd.read_parquet(b/'pairs12.parquet')
a=pd.read_parquet(b/'activities12.parquet')
pro=json.load(open(b/'proteins12.json'))
syn=pd.read_parquet(b/'aliases12.parquet')
def norm(s):return ' '+re.sub('[^a-z0-9]+',' ',str(s).lower()).strip()+' '
aliases=collections.defaultdict(set)
for t,v in zip(syn.target,syn.alias):
 if v and len(norm(v).strip())>=3 and not str(v).isdigit():aliases[t].add(norm(v))
acts=collections.defaultdict(list)
for r in a.itertuples():
 acts[r.doc,r.key].append(r);aliases[r.target].add(norm(r.target_name))
def direct(x):
 return x.target_type=='SINGLE PROTEIN' and x.confidence_score==9 and x.relationship_type=='D' and x.assay_type in ('B','F') and pd.isna(x.variant_id) and not x.data_validity_comment and len(pro[x.target])==1 and bool(pro[x.target][0]['sequence']) and not pro[x.target][0]['homologue']
def infer(q,doc,pk,objective):
 # No episode text, published product, measured values or pair outcome in this function.
 z=norm(objective);p=acts[doc,pk];c={};g=set()
 for x in p:
  if not x.target:continue
  hits=sorted(k.strip() for k in aliases[x.target] if k in z)
  if hits:c[x.target]=hits
  if direct(x):g.add(x.target)
 block=re.search(r'\b(dual|both|simultaneous\w*|herg|undesired|reduce toxicity|spare|liabilit\w*|selectiv\w*|versus|vs|over|avoid\w*|spare\w*|counter\w*|off target|mutant\w*|resistan\w*|isoform\w*|metabol\w*|clearance|solubility|toxicity|permeability|pharmacokinetic\w*|admet|microsom\w*)\b',z)
 strong=set(c)&g
 t=next(iter(strong)) if len(c)==len(strong)==1 and not block else ''
 return dict(query=q,objective=objective,doc=doc,parent=pk,parent_activity_ids=','.join(str(x.activity_id) for x in p),candidate_targets='|'.join(sorted(g)),objective_aliases=json.dumps(c),risk=block.group() if block else '',candidate=t,tier_new='named direct candidate' if t else 'context review' if block and p else 'ambiguous' if len(g)>1 else 'unnamed or indirect' if p else 'no matched parent',released=False)
queries=[]
for q,f in d.groupby('prompt_group_M2'):
 assert f[['doc','pk','objective']].drop_duplicates().shape[0]==1
 x=f.iloc[0];queries.append(dict(split=x.split,previous=x.tier,**infer(q,x.doc,x.pk,x.objective)))
Q=pd.DataFrame(queries);assert len(Q)==3200
Q.to_csv(b/'query_review.csv',index=False)
print(pd.crosstab(Q.split,Q.tier_new).to_string())
print(pd.crosstab(Q[Q.split=='test'].previous,Q[Q.split=='test'].tier_new).to_string())
# Separate retrospective corroboration. Never feed this file to generation.
outs=pd.concat(pd.read_parquet(f) for f in Path('data/v93_recovered_episodes').glob('*_outcomes.parquet'))
outmap=collections.defaultdict(list)
for x in outs[outs.pair_uid.isin(d.pair_uid)].itertuples():outmap[x.pair_uid].append(x)
def match(x,v,u,e):
 if x.standard_relation!='=' or x.data_validity_comment or not e or e.upper()!=str(x.standard_type).upper():return False
 val=fold_difference(to_nm(v,u)[0],to_nm(x.standard_value,x.standard_units)[0])
 return val is not None and val<=1.05
rows=[];links=[]
for r in d.itertuples():
 pa=acts[r.doc,r.pk];ya=acts[r.doc,r.yk]
 shared={v.assay:v for v in pa if v.assay in {w.assay for w in ya}}
 verified=set()
 for o in outmap[r.pair_uid]:
  e=endpoint_type(o.endpoint)
  for x in pa:
   if x.assay not in shared or not match(x,o.value_before,o.units,e):continue
   for y in ya:
    if y.assay!=x.assay or not match(y,o.value_after,o.units,e):continue
    verified.add(x.target)
    links.append(dict(pair_uid=r.pair_uid,outcome=o.outcome_uid,endpoint=o.endpoint,target=x.target,assay=x.assay,before=x.activity_id,after=y.activity_id,description=x.assay_desc))
 rows.append(dict(pair_uid=r.pair_uid,query=r.prompt_group_M2,shared_assays='|'.join(sorted(shared)),matched_targets='|'.join(sorted(verified))))
pd.DataFrame(links).to_csv(b/'retrospective_links.csv',index=False)
R=pd.DataFrame(rows).merge(Q[['query','split','candidate','previous']],validate='m:1')
R['corroboration']=(R.candidate!='')&(R.candidate==R.matched_targets)
R.to_csv(b/'retrospective_pairs.csv',index=False)
for name,g in R.groupby('split'):
 print(name,len(g),sum(g.shared_assays!=''),sum(g.matched_targets!=''),g.corroboration.sum(),g[g.corroboration]['query'].nunique())
