from scaffold_qa import *
from rdkit.Chem import Descriptors
import numpy as np,itertools
r=pd.read_csv(qa/'references.csv',keep_default_na=False)
def indicators(g):
 return {k:bool(re.search(p,g,re.I)) for k,p in dict(identifier=r'\b(?:compound|analog(?:ue)?|ligand|inhibitor|example|derivative)s?\s*(?:no\.?\s*)?\d+[a-z]?\b|\b\d{1,3}[a-z]\b|10\.\d{4,}/',operation=r'\b(replac\w*|substitut\w*|cycliz\w*|cyclis\w*|append\w*|introduc\w*|add(?:ing)?|remov\w*|exchang\w*|extend\w*|shorten\w*|halogenat\w*|fluorinat\w*|rigidif\w*)\b',chemical=r'\b(?:methyl|fluor\w*|chlor\w*|amino|halogen\w*|phenyl|amide|sulfon\w*|linker|aromatic|alkyl|ring|pyrid\w*|hydroxyl|ether|ester|nitrogen|oxygen|carbox\w*|ortho|para|meta)\b').items()}
def category(g):
 return next((k for k,p in [('selectivity','selectiv|specificity'),('exposure','stabil|clearance|metabol|half.life|bioavail|permeab|pharmaco|solub|lipophil'),('safety','toxic|safety|adverse|hERG'),('potency','poten|affinit|inhibit|activ|bind|agonis') ] if re.search(p,g,re.I)),'other')
def risk(g,chunk):
 names=[str(v).strip() for v in chunk.after_label if len(str(v).strip())>1]
 return dict(**indicators(g),literal_product=any(y in g for y in chunk.y),label_overlap=any(re.search(r'(?<!\w)'+re.escape(y)+r'(?!\w)',g,re.I) for y in names))
def band(x,cuts):return str(np.searchsorted(cuts,x,side='right')+1)
def heavy(s):return Chem.MolFromSmiles(s).GetNumHeavyAtoms()
rows=[];ann=[]
for q,c in r.groupby('query'):
 x=c.x.iloc[0];g=qmap[q]['goal_text'];a=risk(g,c);n=len(set(c.y));delta=min(abs(heavy(x)-heavy(y)) for y in c.y)
 rows.append(dict(query=q,paper=c.paper_id.iloc[0],goal=g,**a,multiplicity='1' if n==1 else '2-4' if n<5 else '5+',length=band(len(x),[65,129,193]),size=band(heavy(x),[20,35,50]),magnitude=band(delta,[1,3,6]),similarity=band(max(o.strat.tan(x,y) for y in c.y),[.4,.6,.8]),change='exclusive' if c.alt.all() else 'mixed' if c.alt.any() else 'retained',category=category(g),specificity='operation' if a['operation'] else 'chemical' if a['chemical'] else 'other'))
 for t in c.drop_duplicates('episode_uid').itertuples():
  ann.append(dict(query=q,episode=t.episode_uid,**risk(t.hypothesis_text+' '+t.strategy,c)))
a=pd.DataFrame(rows);a.to_csv(qa/'objective.csv',index=False);pd.DataFrame(ann).to_csv(qa/'annotation_flags.csv',index=False)
print(a[['identifier','operation','chemical','literal_product','label_overlap']].sum(),flush=True)
d=pd.read_json(qa/'prefix.jsonl',lines=True);d=d[(d.budget=='slots')&(d.definition=='Murcko')].merge(a,on=['query','paper'])
s=pd.read_json(F/'query_metrics.jsonl',lines=True)
d=d.merge(s[['model','query','K','truncated','seconds_full_query','tokens_products','product_calls','reasoning_calls','reasoning_tokens']],on=['model','query','K'])
d['trunc']=d.truncated>0
keys=['hit_D','hit_E','hit_P','any_scaffold','alt_scaf_hit']
d=d.sort_values(['model','query','K'])
for j in keys:d['new_'+j]=d[j]-d.groupby(['model','query'])[j].shift(fill_value=0)
out=[]
for field in ['multiplicity','length','size','magnitude','similarity','change','category','specificity','trunc']:
 g=d.groupby(['model','K',field]);v=g[keys+['new_'+j for j in keys]].sum();v['n']=g.size();v['axis']=field;out.append(v.reset_index().rename(columns={field:'level'}))
pd.concat(out).to_csv(qa/'strata.csv',index=False)
d.groupby(['model','K'])[['new_'+j for j in keys]].sum().to_csv(qa/'incremental.csv')
out=[]
for m,g in d[d.K==20].groupby('model'):
 calls=g.product_calls.sum()+g.reasoning_calls.sum();tokens=g.tokens_products.sum()+g.reasoning_tokens.sum();hours=g.seconds_full_query.sum()/3600
 for k in keys:
  n=g[k].sum()
  out.append([m,k,len(g),n,calls,tokens,hours,n*1000/calls if calls else None,n*1e6/tokens if tokens else None,n/hours if hours else None])
pd.DataFrame(out,columns='method outcome n hits calls tokens recorded_hours per_1000_calls per_million_tokens per_recorded_hour'.split()).to_csv(qa/'cost.csv',index=False)
