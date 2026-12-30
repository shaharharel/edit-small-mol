from scaffold_qa import *
from multiprocessing import get_context
import gzip,itertools,statistics
ks=(1,2,5,10,20)
labels=['Murcko','No stereo','Nonempty','Generic','Substantial']
o.strat.tan=functools.lru_cache(100000)(o.strat.tan)
o.met.accept_generated=functools.lru_cache(50000)(o.met.accept_generated)
def fraction(n,d):return n/d if d else None
def work(job):
 m,q,f=job;d=json.load(open(f));r=refs[q];x=r['parent'];raw=o.unpack(m,q,d);ys=[];records=[];stats=[]
 for s in raw:
  a=o.met.accept_generated(s);ys.append(a.key if a.ok and a.key!=x else '')
 for i in range(5):
  sc=lambda z:scaff(z)[i]
  universe={l:{y for y in r[l] if alt(x,y,i)} for l in 'DEP'}
  target={sc(y) for y in universe['D']}
  vals=[y for y in ys if y and alt(x,y,i)]
  typ='exclusive' if len(universe['D'])==len(r['D']) else 'mixed' if target else 'retained'
  if i==2 and (not sc(x) or not any(sc(y) for y in r['D'])):typ='excluded'
  for mode in ['slots','unique'] if not i else ['slots']:
   stream=ys if mode=='slots' else list(dict.fromkeys(y for y in ys if y))
   for k in ks:
    if len(stream)<k:continue
    got=set(stream[:k])-{''};gen={sc(y) for y in got if y in vals};match=gen&target
    b=dict(model=m,query=q,paper=r['paper'],K=k,budget=mode,definition=labels[i],group=typ,alt_scaf_hit=int(bool(match)),alt_scaf_recall=fraction(len(match),len(target)),published=len(match),generated=len(gen),precision=fraction(len(match),len(gen)),matched=sorted(match),reference_scaffolds=len(target))
    for l in 'DEP':
     u=universe[l];b['alt_hit_'+l]=int(bool(u&got));b['alt_recall_'+l]=fraction(len(u&got),len(u));b['eligible_'+l]=int(bool(u))
     b['hit_'+l]=int(bool(set(r[l])&got))
    b['any_scaffold']=int(bool({sc(y) for y in r['D']} & {sc(y) for y in got}-{None}))
    stats.append(b)
 for j,(a,y,s) in enumerate(zip(d['attempts'],ys,raw)):
  p=d.get('plans',[]);p=p[a['plan_index']] if p else {}
  can=o.gen.canon(s) if m in ['M3','M5'] else y
  h=p.get('hypothesis','');st=p.get('strategy','')
  gl=o.check.check_one(st,x,can) if st and can else {}
  loc=o.edit.verify(st,x,can) if st and can else {}
  records.append(dict(model=m,query=q,paper=r['paper'],slot=j+1,plan=a.get('plan_index'),hyp=p.get('hypothesis_index'),x=x,y=y,canonical=can,h=h,s=st,global_check=gl.get('verdict','Missing'),local=loc.get('verdict','Missing'),claims=str(gl.get('per_claim','')),local_detail=str(loc),truncated=a.get('hit_token_limit'),tokens=a.get('n_new_tokens') or a.get('tokens'),seconds=a.get('runtime'),status=a.get('status'),exact=y in r['D'],alt=bool(y and alt(x,y,0)),scaffold_match=bool(y and alt(x,y,0) and scaff(y)[0] in {scaff(t)[0] for t in r['D']}),source=str(f)))
 return stats,records
if __name__=='__main__':
 jobs=[]
 for m in ['M3','M5','M0-Y','Mol2Mol','frequent','random','M1','M0-HSY']:
  base=F/'sealed'/m
  if not base.exists() or len(list(base.glob('*.json')))!=520:continue
  jobs.extend((m,q,base/(q+'.json')) for q in qs if m!='Mol2Mol' or q in clean)
 with get_context('fork').Pool(6) as pool:
  with open(qa/'prefix.jsonl','w') as out,open(qa/'attempts.jsonl','w') as a:
   for j,(rows,details) in enumerate(pool.imap_unordered(work,jobs,chunksize=2)):
    for row in rows:print(json.dumps(row),file=out)
    for row in details:print(json.dumps(row),file=a)
    if j%100==0:print(j,flush=True)
