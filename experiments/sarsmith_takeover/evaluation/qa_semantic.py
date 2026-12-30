from scaffold_qa import *
import numpy as np,torch
from transformers import AutoTokenizer,AutoModel
torch.set_num_threads(4)
a=pd.read_json(qa/'attempts.jsonl',lines=True)
a=a[a.model.isin(['M3','M5'])].drop_duplicates(['model','query','plan']).copy().fillna('')
r=pd.read_csv(qa/'references.csv').drop_duplicates(['query','episode_uid'])
tokenizer=AutoTokenizer.from_pretrained(qa/'encoder',local_files_only=True)
model=AutoModel.from_pretrained(qa/'encoder',local_files_only=True,use_safetensors=True).eval()
texts=sorted(set(a.h)|set(a.s)|set(r.hypothesis_text)|set(r.strategy)|set(r.objective),key=lambda s:(len(s),s))
vec={}
with torch.inference_mode():
 for i in range(0,len(texts),64):
  t=texts[i:i+64];b=tokenizer(t,padding=True,truncation=True,max_length=256,return_tensors='pt')
  z=(model(**b).last_hidden_state*b.attention_mask[:,:,None]).sum(1)
  vec.update(zip(t,torch.nn.functional.normalize(z).numpy()))
  if i%2048==0:print(i,flush=True)
def sim(x,y):return float(vec[x]@vec[y]) if x and y else np.nan
rows=[]
groups=dict(list(r.groupby('query')))
for t in a.itertuples():
 g=groups[t.query]
 vals=[(sim(t.h,v.hypothesis_text),sim(t.s,v.strategy),v.episode_uid) for v in g.itertuples()]
 h,s,e=max(vals,key=lambda x:sum(x[:2]))
 objective=qmap[t.query]['goal_text']
 rows.append(dict(model=t.model,query=t.query,paper=t.paper,plan=t.plan,hyp=t.hyp,episode=e,refs=len(vals),hypothesis=h,strategy=s,paired=(h+s)/2,hs=sim(t.h,t.s),objective_H=sim(t.h,objective),objective_S=sim(t.s,objective),unconditioned_H=max(v[0] for v in vals),generic=bool(o.rc.GENERIC.search(t.s)),operation=bool(o.rc.EDIT_VERB.search(t.s))))
pd.DataFrame(rows).to_csv(qa/'semantic.csv',index=False)
