from retrospective import *
from rdkit import Chem
cache()
a,_=inputs()
@functools.lru_cache(None)
def props(y):return met.qed_sa_distribution([y])
out={};legacy={}
for k,x in a.items():
 print(k,flush=True)
 for q,v in x.items():
  p=gen.canon(Q[q]['parent_smiles']);stream=met.AttemptStream(q,p,v)
  g=list(map(gen.canon,v))
  for n in (1,5,10,20,50):
   if n>len(v):continue
   u=met.unique_non_parent(stream,n)[0];legacy[k,q,n]=set(filter(None,g[:n]))-{p}
   b=met.parent_distance_summary(stream,n)
   b.update({m:statistics.median(t) if (t:=[props(y)[m] for y in u if props(y)[m]!=None]) else None for m in ('median_qed','median_mw','median_clogp')})
   out[k,q,n]=b
pickle.dump((out,legacy),(M/'chem.pkl').open('wb'))
