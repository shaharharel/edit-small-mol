from meeting_snapshot import *
import official as o,reasoning_specificity as spec,memorization_instruments as mem
from sarsmith_eval.baselines.mine_transforms import single_cut_index,single_cut_edits
from rdkit import RDLogger
import functools,itertools,pickle,statistics,multiprocessing as mp,pandas as pd
RDLogger.DisableLog('rdApp.*')
panel=json.loads((dest/'snapshot.json').read_text())['panel']
refs=json.loads((dest/'refs.json').read_text())
paper={q:r['paper'] for q,r in refs.items()}
def textmetrics(args):
 m,f,k=args;data=[dict(json.loads((P/m/(q+'.json')).read_text()),query_id=q) for q in panel]
 units=list(spec.field_units(data,f,k));groups=defaultdict(list)
 for q,t in units:groups[q].append(dict(hypothesis=t))
 near=spec.near_duplicate_sweep(units,paper);mt=spec.length_matched_overlap(units,paper)
 within=spec.within_query_diversity([dict(query_id=q,plans=p) for q,p in groups.items()])
 numbered=[(str(i),t) for i,(q,t) in enumerate(units)];keyed={str(i):paper[q] for i,(q,t) in enumerate(units)}
 lex=mem.publication_vocabulary(numbered,keyed)
 assoc=mem.chemistry_within_paper([dict(parent_smiles=refs[q]['parent'],paper_id=paper[q],text=t) for q,t in units],'text')
 dup=defaultdict(set)
 for q,t in units:dup[spec._norm(t)].add(paper[q])
 return dict(model=m,field=f,K=k,draws=len(units),distinct=len(dup),cross_paper_exact=sum(len(v)>1 for v in dup.values()),mean_words=statistics.mean(len(t.split()) for _,t in units),within_jaccard=within.get('median_within_query_jaccard'),same_paper=near['same_paper_null'].get('median'),cross_paper=near['cross_paper'].get('median'),cross_p99=near['cross_paper'].get('p99'),same_per10k=mt['same_paper_control'].get('per_10k'),cross_per10k=mt['cross_paper'].get('per_10k'),control_ok=mt['control_passes'],nearest_same_paper=lex['nearest_neighbour_same_paper_rate'],null_rate=lex['base_rate_null'],chemistry_delta=assoc.get('difference_high_minus_low'))
@functools.lru_cache(5000)
def idx(x):return single_cut_index(x)
@functools.lru_cache(5000)
def edits(x,y):return single_cut_edits(idx(x),idx(y))
def transforms(p):
 d=pickle.loads(p.read_bytes());q=d[0]['query'];m=d[0]['model']
 if q not in panel:return []
 x=refs[q]['parent'];ys=o.unpack(m,q,json.loads((P/m/(q+'.json')).read_text()))
 targets=set().union(*(edits(x,y) for y in refs[q]['D']))
 out=[];got=set()
 for k,s in enumerate(ys,1):
  v=o.met.accept_generated(s)
  if v.ok and v.key!=x and targets:got.update(edits(x,v.key))
  if k in (1,2,5,10,20):out.append([m,q,k,len(targets),len(targets&got)])
 return out
if __name__=='__main__':
 with mp.get_context('fork').Pool(5) as pool:
  t=pool.map(textmetrics,itertools.product(['M3','M5'],['hypothesis','strategy'],[1,2,5,10]))
  for row in t[:]:
   if row['K']==10:t.append(dict(row,K=20))
  pd.DataFrame(t).to_csv(dest/'specificity.csv',index=False)
  print('text complete',flush=True)
  y=pool.map(transforms,sorted((dest/'metrics').glob('*.pkl')),chunksize=3)
  pd.DataFrame(sum(y,[]),columns=['model','query','K','target_edits','matched_edits']).to_csv(dest/'transforms.csv',index=False)
