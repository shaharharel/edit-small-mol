"""Diagnostic only. Read completed attempts and existing validation material, without scoring changes."""
import json,math,statistics,re,hashlib
from pathlib import Path
import pandas as pd
from sarsmith_model.inference import METHODS,decoding_for_method,resolve_decoding
F=Path.home()/'Documents/SARsmith/final';D=F/'truncation'
read=lambda p:json.loads(p.read_text())
assert read(F/'selection_locked.json')['protocol_sha256']==hashlib.sha256((F/'protocol.json').read_bytes()).hexdigest()
lengths=read(D/'lengths.json')
queries=list(map(json.loads,(F/'test_XG.jsonl').open()))
assert len(lengths)==1644 and len(queries)==520
index={q['query_id']:(q['parent_smiles'],l[0]) for q,l in zip(queries,lengths[1124:])}
def band(n):return '1-64' if n<=64 else '65-128' if n<=128 else '129-192' if n<=192 else '193+'
def repeat(s):
 # Longest contiguous exact repeat with >=4 copies, including one-character loops.
 best=0
 for k in range(1,min(64,len(s)//4)+1):
  run=0
  for a,b in zip(s,s[k:]):
   run=run+1 if a==b else 0
   if run>=3*k:best=max(best,run+k)
 return best
def grams(s):return [s[i:i+12] for i in range(len(s)-11)]
rows=[];seen=set();frozen=[]
for m in ['M0-Y','M1','M3','M5']:
 files=list((F/'sealed'/m).glob('*.json'))+list(D.glob('*/*/sealed/'+m+'/*.json'))
 for p in files:
  d=read(p);q=p.stem
  if (m,q) in seen:continue
  seen.add((m,q));x,n=index[q];a=d['attempts'];plans=d['plans']
  assert [r['attempt_index'] for r in a]==list(range(20)) and all(r['query_id']==q for r in a)
  if m in ['M3','M5']:assert len(plans)==10 and [r['plan_index'] for r in a]==list(range(10))*2
  def add(stage,method,calls):
   cap=decoding_for_method(resolve_decoding('chemdfm_base'),METHODS[method]).max_new_tokens
   for j,c in enumerate(calls):
    actual=bool(c.get('prompt'));t=c.get('tokens',c.get('n_new_tokens'));flag=bool(c.get('hit_token_limit',c.get('truncated',False)))
    assert not c.get('backend_error') and not c.get('error')
    if actual:assert (t>=cap)==flag,(method,t,flag)
    rows.append([m,q,n,band(n),stage,j,len(c.get('prompt') or ''),cap,t,int(actual),int(flag),int(not actual)])
    if m=='M0-Y' and flag:
     y=c['raw_text'].strip();g=set(grams(x));z=grams(y);r=repeat(y);b=repeat(x)
     frozen.append([q,j,n,band(n),len(y),r,b,r>=48 and r>=b+24,sum(s in g for s in z)/max(len(z),1),len(set(z))/max(len(z),1),x.startswith(y) and len(x)>len(y)])
  if m=='M3':add('Joint H+S','M3-R',plans)
  if m=='M5':
   hs=[r['hypothesis_call'] for r in plans if r['hypothesis_call']];assert len(hs)==5
   add('H','M5-H',hs);add('S','M5-S',plans)
  add('Y',m if not plans else m+'-M',a)
df=pd.DataFrame(rows,columns='model query parent_tokens band stage slot prompt_chars cap generated calls hits skipped'.split())
fr=pd.DataFrame(frozen,columns='query slot parent_tokens band chars repeat parent_repeat excess parent_overlap unique_fraction exact_prefix'.split())
def summarize(keys):
 t=df.groupby(keys,sort=False,observed=True).agg(queries=('query','nunique'),calls=('calls','sum'),hits=('hits','sum'),skipped=('skipped','sum')).reset_index()
 t['rate']=t.hits/t.calls;return t
v=pd.DataFrame(lengths[:1124],columns=['parent','bare_eos','tagged_eos']);v['band']=v.parent.map(band)
val=pd.DataFrame([[k,len(g),b,(g.bare_eos>b).sum(),(g.tagged_eos>b).sum()] for k,g in [('All',v),*v.groupby('band')] for b in [192,256,384,512,768]],columns=['Parent tokens','References','Budget','Bare exceeds','Tagged exceeds'])
refs=list(map(json.loads,(F/'extended/Complete_validation.jsonl').open()))
v['query']=[(r['parent_smiles'],r['objective']) for r in refs]
assert set(v['query'])=={(r['parent_smiles'],r['goal_text']) for r in map(json.loads,(F/'validation_XG.jsonl').open())}
checks=[]
for cap in [192,256,384,512,768,'parent + 64','parent + 128']:
 budgets=v.parent.add(int(cap.split()[-1])).clip(lower=192) if isinstance(cap,str) else pd.Series(cap,index=v.index)
 hits=v.tagged_eos>budgets
 checks.append([cap,len(v),int(hits.sum()),int(hits.groupby(v['query']).any().sum()),float(budgets.mean()),int(budgets.max())])
budgetcheck=pd.DataFrame(checks,columns=['Budget floor 192','Records','Tagged too long','Queries affected of 308','Mean budget','Max budget'])
print(budgetcheck.to_string(index=False));print('prefix',sum(fr.exact_prefix),'overlap excess',sum(fr.exact_prefix & fr.excess))
df['prompt_band']=pd.cut(df.prompt_chars,[-1,0,577,800,1100,100000],labels=['No call','1–577','578–800','801–1100','1101+'])
tab=summarize(['model','band','stage']);print(tab.to_string(index=False))
print(fr.groupby('band').agg({'query':'size','excess':'sum','parent_overlap':'median','unique_fraction':'median'}));print('long parent',sum(fr.parent_tokens>=192),'overlap>=.5',sum(fr.parent_overlap>=.5),'excess repeats',sum(fr.excess),'median overlap',fr.parent_overlap.median())
print(val.iloc[:5]);print('matched',len({q for m,q in seen if m=='M3'}&{q for m,q in seen if m=='M5'}))
print(fr.sort_values('repeat',ascending=False).head(4))
with pd.ExcelWriter(D/'Truncation.xlsx',engine='xlsxwriter') as w:
 for name,t in [('Totals',summarize(['model','stage'])),('Parent tokens',tab),('Call prompt characters',summarize(['model','stage','prompt_band'])),('Validation caps',budgetcheck),('Validation lengths',val),('Frozen ceiling events',fr),('Call audit',df)]:
  t.to_excel(w,index=False,sheet_name=name);ws=w.sheets[name];ws.freeze_panes(1,2);ws.set_column(0,len(t.columns)-1,17);ws.autofilter(0,0,len(t),len(t.columns)-1)
  if 'query' in t:ws.set_column(t.columns.get_loc('query'),t.columns.get_loc('query'),38)
  if 'rate' in t:ws.set_column(t.columns.get_loc('rate'),t.columns.get_loc('rate'),14,w.book.add_format({'num_format':'0.00%'}))
