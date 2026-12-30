from retrospective import *
from sarsmith_eval.baselines.mine_transforms import single_cut_index,single_cut_edits
from multiprocessing import Pool
def run():
 scores,ref,_=pickle.load((M/'suite.pkl').open('rb'));_,legacy=pickle.load((M/'chem.pkl').open('rb'))
 keys=set().union(*legacy.values())|{r[0] for r in ref.values()}|set().union(*(r[1] for r in ref.values()))
 print('indexed structures',len(keys))
 with Pool(5) as pool:idx=dict(zip(sorted(keys),pool.imap(single_cut_index,sorted(keys),chunksize=96)))
 @functools.lru_cache(None)
 def edits(p,y):return single_cut_edits(idx[p],idx[y])
 out=[]
 for pop,ids,clean in [('full',set(Q),False),('shared',shared,False),('unexposed',set(Q),True),('paired clean',shared,True)]:
  targets={q:set().union(*(edits(ref[q][0],y) for y in ref[q][2 if clean else 1])) for q in ids}
  targets={q:v for q,v in targets.items() if v}
  for k,x in scores.items():
   if not ids<=x.keys():continue
   for n in [1,5,10,20,50]:
    if n>max(next(iter(x.values()))):continue
    got={q:v&set().union(*(edits(ref[q][0],y) for y in legacy[k,q,n])) for q,v in targets.items()}
    out.append([pop,k,n,len(got),sum(bool(x) for x in got.values()),sum(map(len,got.values())),sum(map(len,targets.values())),len(set().union(*got.values()))])
 json.dump(out,(M/'transforms.json').open('w'))
if __name__=='__main__':run()
