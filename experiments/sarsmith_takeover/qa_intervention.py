"""Prepare the locked, matched product-loss intervention. GPU scoring is a separate call."""
from intervention import EmptyPlan,TASK,cli,prompt_group_key
from sarsmith_model.tasks import Record,render_prompt_body
from sarsmith_model.plan_intervention import _derangement
from sarsmith_model.inference import escape_field_text
from pathlib import Path
import dataclasses,random,hashlib,json,csv,itertools
class Masked(EmptyPlan):
 def get_field(self,name):
  if name in ('hypothesis','strategy'):return getattr(self,name) or ''
  return super().get_field(name)
def panels(base):
 refs=list(csv.DictReader(open(base/'references.csv')))
 flags={(t['query'],t['episode']):any(t[k]=='True' for k in ['literal_product','label_overlap','identifier']) for t in csv.DictReader(open(base/'annotation_flags.csv'))}
 auto={}
 for line in open(base/'reviewed.jsonl'):
  t=json.loads(line)
  if t['slot']==1:auto[t['model'],t['query']]=(t['h'],t['s'])
 groups=list({(v['query'],v['episode_uid']):v for v in refs}.values())
 rng=random.Random(20261230)
 def perm():
  return _derangement(len(groups),rng,lambda i,j:groups[i]['paper_id']==groups[j]['paper_id'] or groups[i]['hypothesis_text']==groups[j]['hypothesis_text'] or groups[i]['strategy']==groups[j]['strategy'])
 p=perm();q=perm()
 lookup={(v['query'],v['episode_uid']):i for i,v in enumerate(groups)}
 for t in refs:
  k=(t['query'],t['episode_uid']);i=lookup[k];d,e=groups[p[i]],groups[q[i]]
  h,s=t['hypothesis_text'],t['strategy']
  arms={'correct':(h,s),'shuffled':(d['hypothesis_text'],d['strategy']),'empty':('',''),'H_only':(h,''),'S_only':('',s),'shuffle_H':(d['hypothesis_text'],s),'shuffle_S':(h,e['strategy']),'independent':(d['hypothesis_text'],e['strategy'])}
  for m in ['M3','M5']:arms[m]=tuple(escape_field_text(x) for x in auto[m,k[0]])
  if not all(all(arms[m]) for m in ['M3','M5']):raise ValueError('Missing autonomous plan, record exclusion before scoring')
  for name,(hh,ss) in arms.items():
   rec=Masked(parent_smiles=t['parent_smiles'],objective=t['objective'],product=t['product_smiles'],hypothesis=hh,strategy=ss,paper_id=t['paper_id'],episode_uid=t['episode_uid'],pair_uid=t['pair_uid'])
   text=render_prompt_body(rec,TASK)
   assert hh in text and ss in text
   yield dict(arm=name,query=k[0],flag=flags[k],record=dataclasses.asdict(rec),prompt_hash=hashlib.sha256(text.encode()).hexdigest())
def score_selected(model,tok,adapter,base):
 # Called only with an already loaded M3-M, after the production GPU queue.
 lock=json.load(open(base.parent/'final/selection_locked.json'))
 assert hashlib.sha256(Path(adapter).read_bytes()).hexdigest()==lock['weights']['M3-M']
 rows=list(map(json.loads,open(base/'conditions.jsonl')))
 old=cli.prompt_group_key
 try:
  for arm in sorted({v['arm'] for v in rows}):
   for omit in [False,True]:
    subset=[v for v in rows if v['arm']==arm and not (omit and v['flag'])]
    records=[Masked(**v['record']) for v in subset]
    keys={id(t):v['query'] for t,v in zip(records,subset)}
    cli.prompt_group_key=lambda rec,*a,**kw:keys[id(rec)]
    out=cli.monitor_value(model,tok=tok,monitor_rows=records,task=TASK,pocket_mode='none',max_len=2048,dedupe_plans=False,training_field_weights=cli._monitor_reference_weights(TASK))
    assert out['monitor_rows_scored']==len(records)
    with open(base/f'product_loss_{arm}_{omit}.json','x') as f:json.dump(out,f)
 finally:cli.prompt_group_key=old
if __name__=='__main__':
 base=Path.home()/'Documents/SARsmith/ScientificQA'
 data=list(panels(base));assert len(data)==19670
 with open(base/'conditions.jsonl','w') as f:
  for v in data:print(json.dumps(v),file=f)
 print(len(data))
