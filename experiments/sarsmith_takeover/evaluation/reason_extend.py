from retrospective import *
from sarsmith_eval.baselines.lm.parsing import parse_generation
from rdkit import Chem
import re
cache()
streams,_=inputs()
rows=[];examples=[];plans=[];fail=[];byplan=[];features=[];info={}
def words(s):return set(re.findall('[a-z0-9-]{4,}',s.lower()))-set('this that with from than have were should would may could will might authors their lead compound'.split())
def overlap(a,b):
 x,y=words(a),words(b)
 return len(x&y)/len(x|y) if x and y else None
def avg(xs):
 v=[x for x in xs if x!=None]
 return statistics.mean(v) if v else None
parents={q:gen.canon(v['parent_smiles']) for q,v in Q.items()}
for arm in ['M3','M2','HSY','M1','Y','drugassist','HSY10']:
 print(arm,flush=True)
 if arm in ('Y','drugassist'):
  raw=defaultdict(list)
  fs=sorted((H/'SARsmith_artifacts_20261227/biu_shards_all').glob('*M0-Y*traces*')) if arm=='Y' else [files[arm]]
  for f in fs:
   for x in map(json.loads,f.open()):raw[x['query_id']].append(x)
  records=[dict(query_id=q,attempts=sorted(v,key=lambda a:a['attempt_index'])) for q,v in raw.items()]
 else:records=load(M/(arm.replace('HSY10','HSY')+'_rows.json'))['rows']
 if arm=='HSY10':
  for rec in records:rec['attempts']=rec['attempts'][:10]
 name='M0-'+arm+'_contract' if arm in ('HSY','Y') else arm
 if arm=='HSY10':name='M0-HSY_contract'
 assert {r['query_id'] for r in records}==set(streams[name])
 checkrows=[]
 for r in records:
  q=r['query_id'];p=parents[q];ref=set(map(gen.canon,Q[q]['direct']));unit={}
  for j,a in enumerate(r['attempts']):
   assert j==a['attempt_index']
   t=a.get('raw_text') or ''
   ok=a.get('status')=='ok'
   info[(name,q,j)]=(ok,a.get('hit_token_limit'),a.get('status'))
   if arm in ('M1','Y','drugassist'):continue
   pl=r['plans'][a['plan_index']] if r.get('plans') else {}
   h=(pl.get('hypothesis') if pl else extract_field(t,'hypothesis')) or ''
   s=(pl.get('strategy') if pl else extract_field(t,'strategy')) or ''
   u=(q,a['plan_index']) if pl else (q,h,s)
   v=unit.setdefault(u,dict(h=h,s=s,ys=[],hit=False,complete=bool(h and s),op=bool(rc.EDIT_VERB.search(s)),claim=bool(check.claims_in(s)[0])))
   y=gen.canon(streams[name][q][j])
   hit=bool(y and y!=p and y in ref)
   if y:v['ys'].append(y)
   v['hit']|=hit
   verdict=check.check_one(s,p,y)['verdict'] if y and s else 'NO_TEXT_OR_PRODUCT'
   local=edit.verify(s,p,y)['verdict'] if y and s else 'NO_TEXT_OR_PRODUCT'
   cat=rc.classify('<hypothesis>'+h+'</hypothesis><strategy>'+s+'</strategy>',y,p)[0] if y else 'no product'
   checkrows.append((q,j,y,hit,verdict,local,cat))
   if y and (hit or verdict=='CONTRADICTED_UNAMBIGUOUS' or local=='VERIFIED_POSITIVE' or y==p):
    kind='direct' if hit else 'copy' if p==y else 'contradiction' if verdict.startswith('CONTRADICTED') else 'feature only'
    if sum(x[0:2]==[arm,kind] for x in examples)<3:
     examples.append([arm,kind,q,j+1,p,y,y if hit else sorted(ref)[0],h,s,Q[q]['objective'],verdict,local])
  for v in unit.values():
   h,s=v['h'],v['s'];ys=v['ys']
   if not h and not s:continue
   lit=Q[q]['reasoning']
   features.append(dict(arm=arm,q=q,h=h,s=s,op=v['op'],claim=v['claim'],complete=v['complete'],hit=v['hit'],objective=overlap(h+' '+s,Q[q]['objective']),hs=overlap(h,s),href=overlap(h,lit.get('hypothesis') or ''),sref=overlap(s,lit.get('strategy') or ''),ys=ys))
 if not checkrows:continue
 for label,ids in [('available',set(streams[name])),('shared',shared),('R100',set((B/'e2dev_populations/reasoning_100.txt').read_text().split())&set(streams[name]))]:
  part=[x for x in checkrows if x[0] in ids]
  if not part:continue
  original=plan.analyse(records,arm,parents,ids)
  v=[x for x in features if x['arm']==arm and x['q'] in ids]
  counts=collections.Counter(x[4] for x in part);loc=collections.Counter(x[5] for x in part);cats=collections.Counter(x[6] for x in part)
  within=[];between=[]
  for q in ids:
   groups=[x['ys'] for x in v if x['q']==q]
   for i,z in enumerate(groups):
    within.extend(DataStructs.TanimotoSimilarity(met._fp(a),met._fp(b)) for a,b in itertools.combinations(z,2))
    if arm=='M3':
     between.extend(DataStructs.TanimotoSimilarity(met._fp(a),met._fp(b)) for a in z for zz in groups[:i] for b in zz)
  byplan.append(dict(arm=arm,panel=label,queries=len(ids),attempts=len(part),units=len(v),distinct_H=len({(x['q'],x['h']) for x in v if x['h']}),distinct_S=len({(x['q'],x['s']) for x in v if x['s']}),**{k:avg([x[k] for x in v]) for k in ('complete','op','claim','objective','hs','href','sref')},same_plan_tan=avg(within) if arm=='M3' else None,cross_plan_tan=avg(between),same_pairs=len(within) if arm=='M3' else None,cross_pairs=len(between) if arm=='M3' else None,**{k:a for k,a in original['plan_level_reasoning_quality'].items() if type(a) in (int,float)}))
  rows.append(dict(arm=arm,panel=label,attempts=len(part),products=sum(bool(x[2]) for x in part),**counts,**{'local '+k:a for k,a in loc.items()},**cats))
  for f in ['op','claim','complete','objective','href','sref']:
   for flag in (True,False):
    a=[x for x in v if x[f]!=None and bool(x[f])==flag]
    if a:plans.append([arm,label,f,flag,len(a),sum(x['hit'] for x in a),avg([x['hit'] for x in a]),len({x['q'] for x in a})])
pickle.dump((byplan,rows,plans,examples,info),(M/'plans.pkl').open('wb'))
