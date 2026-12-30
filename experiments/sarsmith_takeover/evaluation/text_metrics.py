from retrospective import *
from multiprocessing import Pool
import reasoning_specificity as spec,memorization_instruments as mem
def one(args):
 arm,field=args
 rows=load(M/(arm+'_rows.json'))['rows']
 paper={q:r['paper_id'] for q,r in Q.items()}
 results=[]
 for label,ids in [('shared',shared),('available',set(Q))]:
  if arm=='M2' and label=='available':continue
  units=list(spec.field_units([x for x in rows if x['query_id'] in ids],field,10))
  numbered=[(str(i),text) for i,(q,text) in enumerate(units)]
  keyed={str(i):paper[q] for i,(q,text) in enumerate(units)}
  links=[dict(parent_smiles=Q[q]['parent_smiles'],paper_id=paper[q],text=t) for q,t in units]
  near=spec.near_duplicate_sweep(units,paper)
  lex=mem.publication_vocabulary(numbered,keyed)
  assoc=mem.chemistry_within_paper(links,'text')
  mt=spec.length_matched_overlap(units,paper)
  groups=defaultdict(list)
  for q,t in units:groups[q].append(dict(hypothesis=t))
  within=spec.within_query_diversity([dict(query_id=q,plans=p) for q,p in groups.items()])
  results.append(dict(Arm=arm,Field=field,Panel=label,K=10,Units=len(units),Queries=len(groups),Distinct=len({spec._norm(t) for _,t in units}),Words=statistics.mean(len(t.split()) for _,t in units),Within=within.get('median_within_query_jaccard'),SamePaper=near['same_paper_null']['median'],CrossPaper=near['cross_paper']['median'],CrossP99=near['cross_paper']['p99'],MatchedWithin10k=mt['same_paper_control']['per_10k'],MatchedCross10k=mt['cross_paper']['per_10k'],ControlOK=mt['control_passes'],NearestPaper=lex['nearest_neighbour_same_paper_rate'],Null=lex['base_rate_null'],ChemistryDelta=assoc.get('difference_high_minus_low')))
 return results
if __name__=='__main__':
 with Pool(5) as pool:
  results=pool.map(one,itertools.product(['M2','M3','HSY'],['hypothesis','strategy']))
 json.dump(sum(results,[]),(M/'text_metrics.json').open('w'))
