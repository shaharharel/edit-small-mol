"""12K reporting adapter for the existing metrics and publication bootstrap."""
import json,dataclasses,statistics,hashlib
from pathlib import Path
import pandas as pd
from rdkit import Chem
import stratified_recovery as strat
from functools import lru_cache
from itertools import combinations
@lru_cache(maxsize=100000)
def properties(y):return met.qed_sa_distribution([y])

from sarsmith_eval.splits.sarsmith12k import official_populations,validate_comparison,digest
from sarsmith_eval.scoring import metrics as met,maxtan as mt
from sarsmith_eval.baselines.lm.parsing import parse_benchmark_product as parse_generation
from sarsmith_eval.baselines.reasoning_report import extract_field
from paper_clustered_uncertainty import clustered_ci_columns
from reasoning_specificity import field_units
import e2dev_full_table as gen,reasoning_consistency as rc,structural_strategy_check as check,verify_local_edit as edit
from register import R
root=R.parent/'final'
def unpack(m,q,doc):
 rows=doc['attempts']
 assert len(rows)==20 and [r['attempt_index'] for r in rows]==list(range(20))
 assert all(r['query_id']==q and not r.get('backend_error') for r in rows)
 if m in ('M3','M5'):assert [a['plan_index'] for a in rows]==list(range(10))*2 and len(doc['plans'])==10
 return [((r.get('product_smiles_raw') if m in ('Mol2Mol','frequent','random') else
           parse_generation(r.get('raw_text') or '',allow_tier3=True).smiles) or '') for r in rows]
def terminal_product_diagnostic(text):
 """Diagnostic only. Does the final product field parse in isolation?
 Never changes the frozen benchmark recovery stream or forgives malformed reasoning.
 """
 import re
 from sarsmith_eval.baselines.lm.parsing import strip_think
 body,_=strip_think(text or '')
 if len(re.findall(r"</?product>",body,re.I))!=2 or re.search(r"\bproduct\s*:",body,re.I):return None
 m=re.search(r"(<product>[^<>]*</product>)\s*(?:<\|im_end\|>)?\s*$",body,re.I)
 if not m:return None
 return parse_generation(m[1],allow_tier3=False).smiles

def score(m,q,doc,ref,training=None,*,extended=False,prepared=None):
 # A portable stream has already passed indexed input validation. Keep the
 # stricter campaign-specific validation above its legacy extraction path.
 if prepared is not None:
  raw=prepared["products"]
  n=len(raw)
  if n!=len(doc["attempts"]) or not n: raise ValueError("invalid prepared stream")
 elif extended:
  from sarsmith_model.round2 import IDS
  if m not in (*IDS, "F1", "F4", "F5") or doc['model']!=m or q!=doc['query_id']:raise ValueError('attempt identity')
  attempts=doc['attempts']
  n=len(attempts)
  if n not in (1,2,5,10,20) or any(r['attempt_index']!=i or r['query_id']!=q or r.get('backend_error') or r['attempt_id']!=doc['identity']+'-'+str(i) for i,r in enumerate(attempts)):
   raise ValueError('invalid Extended attempt stream')
  raw=[parse_generation(r.get('raw_text') or '',allow_tier3=True).smiles or '' for r in attempts]
 else:raw=unpack(m,q,doc)
 stream=met.AttemptStream(q,ref.parent_key,raw)
 refs={l:getattr(ref,l) for l in 'DEP'}
 if prepared is not None: refs['S']=ref.S
 reasoning=(m not in ('A1','F1')) if extended else m in ('M3','M5','M0-HSY','ChemDFM-reasoning')
 plans=doc.get('plans',[])
 a=doc['attempts']
 diag=[]
 if prepared is not None:
  reasoning=bool(plans)
  diag=prepared['diagnostics']
 elif reasoning:
  for i,r in enumerate(a):
   plan=plans[r['plan_index']] if plans else {}
   s=plan.get('strategy') if plans else extract_field(r.get('raw_text') or '','strategy')
   y=gen.canon(raw[i])
   diag.append((check.check_one(s,ref.parent_key,y)['verdict'],edit.verify(s,ref.parent_key,y)['verdict']) if s and y else (None,None))
 for k in (prepared['k'] if prepared is not None else (1,2,5,10,20)):
  if (extended or prepared is not None) and k>n:continue
  v=met.score_query(stream,refs,k,training_keys=training)
  valid=[got.key for y in raw[:k] if (got:=met.accept_generated(y)).ok]
  sc={gen.scaffold(y) for y in ref.D}
  g={gen.scaffold(y) for y in valid}
  novel=sc-{gen.scaffold(ref.parent_key)}
  tan=mt.max_tan_at_k(stream,sorted(ref.D),k)
  base=mt.parent_baseline_maxtan(stream,sorted(ref.D))
  row=dict(model=m,query=q,paper=ref.paper_id,K=k,valid=v.validity,unique=len(set(valid)),duplicates=len(valid)-len(set(valid)),parent=v.n_parent_copies,
           yield_nonparent=v.non_parent_yield,diversity=v.internal_diversity,scaffold=int(bool(sc&g)),
           novel_scaffold=int(bool(novel&g)) if novel else None,max_tan=tan.value,parent_baseline=base,
           delta_tan=tan.value-base if tan.value is not None and base is not None else None,
           truncated=sum(bool(r.get('hit_token_limit')) for r in a[:k]))
  row.update(met.parent_distance_summary(stream,k))
  row['training_novelty']=v.training_novelty
  row['episode_only']=v.episode_only_hit
  row['paper_only']=v.paper_only_hit
  row['failed_paths']=sum(r.get('status')=='plan_malformed' for r in a[:k])
  row['status_counts']={s:sum(r.get('status')==s for r in a[:k]) for s in set(r.get('status') for r in a[:k]) if s}
  row['seconds_full_query']=doc.get('seconds')
  row['peak_bytes']=doc.get('peak')
  row['product_calls']=sum(bool(r.get('prompt')) for r in a[:k])
  row['tokens_products']=sum((r.get('n_new_tokens') or r.get('tokens') or 0) for r in a[:k])
  row['scaffold_diversity']=len(g)
  row['raw_parseable']=sum(bool(y and Chem.MolFromSmiles(y)) for y in raw[:k])
  row['chemistry_failures']=k-v.n_valid
  row['unique_nonparent']=len(v.u_k)
  row['native_ok']=sum(r.get('status')=='ok' for r in a[:k])
  for key in ('median_qed','median_mw','median_clogp'):
   nums=[properties(y)[key] for y in v.u_k if properties(y)[key] is not None]
   row[key]=statistics.median(nums) if nums else None
  row['direct_strata']=[dict(stratum=strat.sim_bin(strat.tan(ref.parent_key,t)),
       scaffold='retain' if gen.scaffold(t)==gen.scaffold(ref.parent_key) else 'change',
       hit=t in v.u_k) for t in sorted(ref.D)]
  for l,t in refs.items():
   row['hit_'+l]=v.hit[l];row['recall_'+l]=v.recall[l];row['recovered_'+l]=sorted(set(v.u_k)&t)
  if reasoning:
   for f in ('hypothesis','strategy'):
    values=[s for _,s in field_units([dict(doc,query_id=q)],f,k) if s]
    row[f+'_present']=len(values);row[f+'_distinct']=len(set(values))
    row[f+'_draws']=min(k,5 if m=='M5' and f=='hypothesis' else 10 if plans else 20)
   row['plan_draws']=min(k,10) if plans else k
   if plans:
    used=plans[:min(k,10)] if prepared is None or prepared.get("round2") else [plans[j] for j in sorted({r["plan_index"] for r in a[:k]})]
    row['reasoning_calls']=sum(bool(p.get('prompt'))+bool(p.get('hypothesis_call')) for p in used)
    row['reasoning_tokens']=sum((p.get('n_new_tokens') or 0)+((p.get('hypothesis_call') or {}).get('tokens') or 0) for p in used)
    row['complete_plans']=sum(bool(p.get('ok')) for p in used)
    row['unique_plans']=len({(p.get('hypothesis'),p.get('strategy')) for p in used if p.get('ok')})
    row['strategy_operations']=sum(bool(rc.EDIT_VERB.search(p.get('strategy') or '')) for p in used)
    row['generic']=sum(bool(rc.GENERIC.search(p.get('strategy') or '')) for p in used)
    ys=[gen.canon(y) for y in raw[:k]]
    pairs=[(a[i]['plan_index']==a[j]['plan_index'],strat.tan(ys[i],ys[j]))
           for i,j in combinations(range(k),2) if ys[i] and ys[j]]
    for same in (True,False):
     vals=[t for match,t in pairs if match==same and t is not None]
     row['within_plan' if same else 'between_plan']=statistics.mean(vals) if vals else None
   row['contradictions']=sum(c=='CONTRADICTED_UNAMBIGUOUS' for c,_ in diag[:k])
   row['undecidable']=sum(c=='NOT_DECIDABLE' for c,_ in diag[:k])
   row['verified_local']=sum(t=='VERIFIED_POSITIVE' for _,t in diag[:k])
   row['missing_text_or_product']=sum(c is None for c,_ in diag[:k])
  if extended or prepared is not None or m in ("random","frequent","Mol2Mol"):
   supported=novel
   alternative={y for y in ref.D if gen.scaffold(y) in supported}
   row['alternative_scaffold_recall']=len(supported&g)/len(supported) if supported else None
   row['distinct_alt_recovered']=len(supported&g)
   row['exact_change']=int(bool(alternative&set(v.u_k))) if alternative else None
   row['exact_change_recall']=len(alternative&set(v.u_k))/len(alternative) if alternative else None
  if prepared is not None:
   row.update(reference_counts=v.n_reference,uniqueness=v.uniqueness,series_only=v.series_only_hit)
   if plans:
    row['hypothesis_draws']=len({p['hypothesis_index'] for p in used})
    row['strategy_draws']=row['plan_draws']=len(used)
  if extended or prepared is not None:
   diagnostics=[terminal_product_diagnostic(r.get('raw_text')) for r in a[:k]]
   row['isolated_tag_valid_v1']=sum(met.accept_generated(y).ok for y in diagnostics if y)
   row['valid_tag_lost_by_parser_v1']=sum(bool(y and met.accept_generated(y).ok and not raw[i]) for i,y in enumerate(diagnostics))
   row['strict_schema']=sum(r['status']=='ok' for r in a[:k])
   if plans:
    selected=[plans[j] for j in sorted({r['plan_index'] for r in a[:k]})]
    row['hypothesis_draws']=len({p['hypothesis_index'] for p in selected})
    row['strategy_draws']=row['plan_draws']=len(selected)
   if prepared is not None and not doc.get('calls'):
    yield row
    continue
   used={('Y',i) for i in range(k)}|{('HSY',i) for i in range(k)}|{('S',i%10) for i in range(k)}|{('H',i%5) for i in range(k)}
   calls=[v for name,v in doc['calls'].items() if (v['task'],int(name.split('-')[-1])) in used]
   row['calls']=len(calls)
   row['total_generated_tokens']=sum(v['n_new_tokens'] for v in calls)
   row['truncated_calls']=sum(v['hit_token_limit'] for v in calls)
   row['runtime']=sum(v['runtime'] for v in calls)
   row['product_calls']=sum(v['task'] in ('Y','HSY') for v in calls)
   row['reasoning_calls']=sum(v['task']!='Y' for v in calls)
   row['reasoning_tokens']=None if any(v['task']=='HSY' for v in calls) else sum(v['n_new_tokens'] for v in calls if v['task']!='Y')
  yield row

def report():
 from exposure12k import refs12
 protocol=json.loads((root/'protocol.json').read_text())
 locked=json.loads((root/'selection_locked.json').read_text())
 assert protocol['protocol']=='frozen' and locked['protocol_sha256']==digest(root/'protocol.json')
 assert set(locked['verified_architectures'])=={'M1','M3','M5'}
 refs=refs12()
 training={gen.canon(json.loads(line)['product']) for line in (root/'production/Complete_train.jsonl').open()}
 clean=set((R/'SARsmith-12K-v1/sealed_clean_ids.txt').read_text().split())
 assert len(clean)==428 and clean<=refs.keys()
 data=[]
 for m in protocol['frozen_methods']:
  folder=root/'sealed'/m
  if not folder.exists() or len(list(folder.glob('*.json')))!=520:continue
  for q,r in refs.items():
   data.extend(score(m,q,json.loads((folder/(q+'.json')).read_text()),r,training))
 if not data:return
 df=pd.DataFrame(data)
 df.to_json(root/'query_metrics.jsonl',orient='records',lines=True)
 tables=[];contrasts=[]
 for (m,k),g in df.groupby(['model','K']):
  for pop in official_populations(m):
   part=g if pop=='Test-Full' else g[g['query'].isin(clean)]
   row=part.mean(numeric_only=True).to_dict()
   row.update(model=m,population=pop,queries=len(part))
   for l in 'DEP':
    row['distinct_'+l]=len(set().union(*part['recovered_'+l]))
    row['hits_'+l]=int(part['hit_'+l].sum())
    row['denominator_'+l]=int(part['hit_'+l].count())
   tables.append(row)
 for k,frame in df.groupby('K'):
  base=frame.set_index(['model','query']).sort_index()
  methods=sorted(frame.model.unique())
  for left in ('M3','M5'):
   if left not in methods:continue
   for right in methods:
    if right==left or (left,right)==('M3','M5'):continue
    validate_comparison('Test-Full','Test-Full')
    x,y=base.loc[left],base.loc[right]
    assert x.index.equals(y.index) and x.paper.equals(y.paper) and len(x)==520
    cols=['hit_D','hit_E','hit_P','recall_D','valid','yield_nonparent']
    diff=(x[cols]-y[cols]).to_numpy()
    for metric,(delta,lo,hi) in zip(cols,clustered_ci_columns(x.paper.tolist(),diff,n_boot=10000,seed=20261227)):
     contrasts.append(dict(left=left,right=right,K=k,n=520,metric=metric,delta=delta,low=lo,high=hi))
 out=root/'official.tmp.xlsx'
 with pd.ExcelWriter(out,engine='xlsxwriter') as writer:
  for title,frame in [('Test results',pd.DataFrame(tables)),('Paired 95% intervals',pd.DataFrame(contrasts))]:
   frame.to_excel(writer,sheet_name=title,index=False)
   ws=writer.sheets[title];ws.freeze_panes(1,2);ws.set_column(0,len(frame.columns),18)
 out.replace(root/'official.xlsx')
if __name__=='__main__':report()
