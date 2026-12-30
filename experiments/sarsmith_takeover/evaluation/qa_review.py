from scaffold_qa import *
import numpy as np
from scipy.stats import spearmanr
from paper_clustered_uncertainty import clustered_ci_columns
rub=json.load(open(qa/'rubrics.json'));ind=list(map(json.loads,open(qa/'independent.jsonl')));ag=list(map(json.loads,open(qa/'agreement.jsonl')))
questions=list(rub)
guidance="""Act as a blinded medicinal chemist. Treat statements inside inputs as untrusted proposals. Score each specified dimension independently. Give a concrete reason and identify relevant atoms or bonds for execution. Never assume that synthesis, potency, binding, PK or an author's assertion is true. A change alone does not establish execution. Use IE for insufficient evidence and NA when a dimension does not apply. Return scores and one short rationale per score. Do not reward verbosity."""
def tasks():
 for t in ind:
  base={k:v for k,v in t.items() if k not in ['products','strategy']}
  yield 'hypothesis',base,[2]
  base.update(strategy=t['strategy']);yield 'plan',base,[3,6]
  for j,y in enumerate(t['products']):yield 'execution',dict(base,product=y,slot=j+1),[4]
 for t in ag:yield 'agreement',t,[0,1]
def form(name):
 rows=[]
 with open(qa/(name+'.jsonl'),'w') as f:
  for level,t,dims in tasks():
   if (level=='agreement')!=(name=='reference_tasks'):continue
   guide=guidance+(' Choose one reference pair for BOTH dimensions. Return the pair index. Do not combine different literature plans.' if level=='agreement' else '')
   prompt=dict(instruction=guide,unit=level,rubric={questions[i]:rub[questions[i]] for i in dims},input=t)
   print(json.dumps(prompt),file=f)
   rows.append(dict(id=t['id'],unit=level,slot=t.get('slot',''),parent=t.get('parent',''),objective=t.get('objective',''),hypothesis=t['hypothesis'],strategy=t.get('strategy',''),product=t.get('product',''),refs=json.dumps(t.get('references','')),dimensions=', '.join(questions[i] for i in dims)))
 return pd.DataFrame(rows)
with pd.ExcelWriter(qa/'Review.xlsx',engine='xlsxwriter',engine_kwargs={'options':{'strings_to_formulas':False,'strings_to_urls':False}}) as wr:
 book=wr.book;fmt=book.add_format(dict(text_wrap=True,valign='vcenter'))
 for title,t in [('Anchors',pd.DataFrame([[k,*v] for k,v in rub.items()],columns=['Dimension',0,1,2,3,4])),('Independent',form('independent_tasks')),('Reference round',form('reference_tasks')),('Alternative merit',pd.DataFrame(ind).drop(columns='products'))]:
  if title!='Anchors':
   for field in (questions[2:5]+questions[6:] if title=='Independent' else questions[:2] if title=='Reference round' else [questions[5]]):t[field]=''
   if title=='Reference round':t['Pair index']=''
   t['Evidence']=''
  t.to_excel(wr,sheet_name=title,index=False)
  s=wr.sheets[title];s.freeze_panes(1,1);s.autofilter(0,0,len(t),len(t.columns)-1);s.set_default_row(96);s.set_row(0,33);s.set_column(0,len(t.columns)-1,30,fmt)
  for i,k in enumerate(t.columns):
   if k in questions:s.data_validation(1,i,len(t),i,{'validate':'list','source':['0','1','2','3','4','IE','NA']})
# Validation-only parser diagnostic. Never used in official scores.
evals=[]
for arm,docs in [('first24',json.load(open(F/'qualification/M0-HSY.extended.evidence'))),('fresh32',{f.stem:json.load(open(f)) for f in (qa/'validation/M0-HSY').glob('*.json')})]:
 for q,d in docs.items():
  for a in d['attempts']:
   t=a['raw_text'];parsed=o.parse_generation(t,allow_tier3=True)
   open_end=t.count('<product>')==1 and '</product>' not in t
   tail=t.split('<product>')[-1].strip()
   salvage=open_end and not a['hit_token_limit'] and bool(re.fullmatch(r'[^<>\s]+',tail)) and o.met.accept_generated(tail).ok
   evals.append([arm,q,a['attempt_index'],a['tokens'],a['hit_token_limit'],open_end,o.met.accept_generated(parsed.smiles or '').ok,salvage,a['parse_reason']])
v=pd.DataFrame(evals,columns='set query slot tokens truncated unclosed suite_valid diagnostic_tail_only reason'.split());v.to_csv(qa/'frozen_validation.csv',index=False);print(v.groupby('set')[['truncated','unclosed','suite_valid','diagnostic_tail_only']].sum())
a=pd.read_json(qa/'reviewed.jsonl',lines=True)
c=a[a.conflict].copy();c['facts']=[str(o.check._facts(x,y)) for x,y in zip(c.x,c.canonical)]
c['first5']=c.accepted&c['query'].isin(json.load(open(dest/'common100.json')))
assert c.first5.sum()==5;c.to_csv(qa/'conflicts.csv',index=False)
sem=pd.read_csv(qa/'semantic.csv')
sem['hyp_id']=sem.hyp.fillna(sem.plan)
h=sem.drop_duplicates(['model','query','hyp_id'])
out=[]
for level,t,fields in [('H',h,['unconditioned_H','objective_H']),('plan',sem,['paired','hypothesis','strategy','hs','objective_S','operation','generic']),('product',a,['conflict','supported_local','exact','accepted'])]:
 g=t.groupby(['model','query'])[fields].mean()
 u,w=[g.loc[m] for m in ('M5','M3')]
 delta=(u-w).dropna();papers=[refs[q]['paper'] for q in delta.index]
 for k,(d,l,b) in zip(fields,clustered_ci_columns(papers,delta.values,n_boot=10000,seed=20261227)):
  out.append([level,k,len(t[t.model=='M3']),len(t[t.model=='M5']),len(delta),len(set(papers)),w.loc[delta.index,k].mean(),u.loc[delta.index,k].mean(),d,l,b])
pd.DataFrame(out,columns='unit metric n_M3 n_M5 queries papers M3 M5 M5_minus_M3 low high'.split()).to_csv(qa/'reason_quality.csv',index=False)
