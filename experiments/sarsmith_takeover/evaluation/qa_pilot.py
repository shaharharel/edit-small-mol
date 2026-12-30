from scaffold_qa import *
from sarsmith_model.plan_intervention import _derangement
import random,uuid,hashlib
from rdkit.Chem import Draw
rng=random.Random(20261230)
r=pd.read_csv(qa/'references.csv',keep_default_na=False)
g=r.sort_values('episode_uid').drop_duplicates(['query','episode_uid'])
a=pd.read_json(qa/'reviewed.jsonl',lines=True).fillna('')
obj=pd.read_csv(qa/'objective.csv')
ids=[]
for typ,n in [('exclusive',29),('mixed',6),('retained',15)]:
 chunk=obj[obj.change==typ].sort_values(['category','length','query'])
 ids.extend(chunk.iloc[int((j+.5)*len(chunk)/n)]['query'] for j in range(n))
assert len(set(ids))==50
rows=[];key=[]
def blind():return uuid.UUID(int=rng.getrandbits(128)).hex[:16]
def add(q,m,p,h,s,ys,kind,group=''):
 tag=blind()
 rows.append(dict(id=tag,parent=refs[q]['parent'],objective=qmap[q]['goal_text'],hypothesis=h,strategy=s,products=ys))
 key.append(dict(id=tag,query=q,paper=refs[q]['paper'],method=m,plan=p,control=kind,group=group))
agent=a.set_index(['model','query','plan']).sort_index()
allrefs={q:[dict(episode=t.episode_uid,hypothesis=t.hypothesis_text,strategy=t.strategy) for t in sub.itertuples()] for q,sub in g.groupby('query')}
for j,q in enumerate(ids):
 for m in ['M3','M5']:
  picks=rng.sample(range(5),2)
  for i in picks:
   p=i+5*rng.randrange(2);v=agent.loc[(m,q,float(p))].sort_values('slot');assert len(v)==2
   add(q,m,p,v.h.iloc[0],v.s.iloc[0],v.y.tolist(),'candidate')
paraphrases=[('412979','Shortening the distal tail could relieve crowding near 1202R.','Use a shorter ring system at the tail.'),('99ead1','The groups at positions 3 and 4 should be held in a fixed geometry.','Build a fused ring to restrict their motion.'),('ded564','Inhibition may require retention of an anionic group.','Exchange it for a bioisostere.'),('35dbe8','A propeller-like scaffold could be a PI3Kδ inhibitor.','Switch the known inhibitor core for a bioisosteric framework.'),('0d733d','Reducing the basicity of N1 may suppress nitrilium formation.','Place an electron-withdrawing group at C8 to lower N1 pKa.')]
for j,(prefix,h,s) in enumerate(paraphrases):
 t=g[g['query'].str.startswith(prefix)].iloc[0];d=g[g.paper_id!=t.paper_id].iloc[10+j];q=t['query']
 for name,H,S,Y in [('published',t.hypothesis_text,t.strategy,t.y),('paraphrase',h,s,t.y),('shuffled H',d.hypothesis_text,t.strategy,t.y),('shuffled S',t.hypothesis_text,d.strategy,t.y),('mismatched product',h,s,d.y),('contradiction',h,'Add two new fluorine substituents to the parent.',t.x),('generic','Improve the molecule.','Optimize the compound.',t.y),('verbose',h+' This is the working hypothesis for this particular compound.',s,t.y),('duplicate',h,s,t.y)]:
  add(q,'control',-1,H,S,[Y],name,j)
rng.shuffle(rows)
keys={v['id']:v for v in key}
rubs={
'H agreement':['Opposite causal claim','Same topic only','One shared premise','Same mechanism with minor differences','Equivalent premise, direction and qualification'],
'S agreement':['Opposite intervention','Shared vocabulary only','Shared operation, different target','Same operation and site with minor scope difference','Equivalent edit, location and constraints'],
'Plausibility':['Chemically impossible','Unsupported rationale with major defect','Plausible but weakly grounded','Chemically justified with relevant caveats','Specific falsifiable mechanism, sound premises and clear limits'],
'Coherence':['Strategy defeats premise','Unrelated intervention','Partial link with important gap','Addresses premise with small gap','Directly tests the premise with interpretable change'],
'Execution':['Product opposes explicit edit','Edit absent','Partial change or wrong site','Primary edit present with extra changes','All specified edits and constraints met'],
'Alternative merit':['Chemically untenable','No defensible rationale','Plausible but underspecified alternative','Distinct actionable design with rationale','Distinct falsifiable design with tradeoffs and feasible test'],
'Objective relevance':['Opposes goal','Generic improvement only','One objective facet addressed','Specific link to desired endpoint','Directly addresses endpoint, direction and constraints']}
(qa/'rubrics.json').write_text(json.dumps(rubs,indent=2))
pd.DataFrame(key).to_csv(qa/'PRIVATE-key.csv',index=False)
with open(qa/'independent.jsonl','w') as f,open(qa/'agreement.jsonl','w') as b:
 for z in rows:
  print(json.dumps(z),file=f)
  pairs=[dict(hypothesis=v['hypothesis'],strategy=v['strategy']) for v in allrefs[keys[z['id']]['query']]]
  print(json.dumps(dict(id=z['id'],hypothesis=z['hypothesis'],strategy=z['strategy'],references=pairs)),file=b)
from html import escape
import base64,io
def structure(x):
 if not x:return 'Product unavailable'
 buf=io.BytesIO();Draw.MolToImage(Chem.MolFromSmiles(x),size=(340,220)).save(buf,format='PNG')
 return '<img alt="structure" src="data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()+'">'
with open(qa/'Chemist.html','w') as f:
 print('<meta charset=utf-8><style>body{font:17px system-ui;max-width:1080px;margin:auto;color:#173449}section{border-top:3px solid teal;padding:18px;break-inside:avoid}</style><h1>Independent review</h1>Use the independent rating form. Structures show parent then product(s) in order. Rate the hypothesis before consulting products. Do not infer activity from structural agreement.',file=f)
 for z in rows:print('<section><h3>'+z['id']+' · '+escape(z['objective'])+'</h3><p>H · '+escape(z['hypothesis'])+'</p><p>S · '+escape(z['strategy'])+'</p>'+''.join(structure(y) for y in [z['parent']]+z['products'])+'</section>',file=f)
print(len(ids),len(set(refs[q]['paper'] for q in ids)),len(rows))
