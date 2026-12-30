from retrospective import *
import hit_conditioned_edits as edits
from rdkit import Chem
scores,refs,_=pickle.load((M/'suite.pkl').open('rb'))
_,legacy=pickle.load((M/'chem.pkl').open('rb'))
@functools.lru_cache(None)
def describe(p,y):return edits.descr(Chem.MolFromSmiles(p),Chem.MolFromSmiles(y))
rows=[]
for name,ids in [('full',set(Q)),('shared',shared)]:
 for k,a in scores.items():
  if not ids<=set(a):continue
  for n in [1,5,10,20,50]:
   if n>max(next(iter(a.values()))):continue
   buckets=defaultdict(list)
   for q in sorted(ids):
    p,d,*_=refs[q]
    for y in sorted(legacy[k,q,n]):buckets['direct' if y in d else 'other'].append(describe(p,y))
   for b,v in buckets.items():rows.append([name,k,n,b,len(v),*[statistics.mean(float(z[l]) for z in v) for l in ['tanimoto','d_heavy','d_mw','scaffold_retained','mmp_like']]])
json.dump(rows,(M/'edit_summaries.json').open('w'))
