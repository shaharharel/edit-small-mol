from retrospective import *
from paper_clustered_uncertainty import clustered_ci_columns
import numpy as np
cache()
scores,refs,src=pickle.load((M/'suite.pkl').open('rb'))
chem,legacy=pickle.load((M/'chem.pkl').open('rb'))
plans,execution,utility,examples,info=pickle.load((M/'plans.pkl').open('rb'))
pops={k:set((B/'e2dev_populations'/(k+'.txt')).read_text().split()) for k in ['full_381','strict_337','ref_filtered_360','small_molecule_353','reasoning_100']}
pops['shared_256']=shared
for k in ('strict_337','ref_filtered_360'):pops[k+'_paired']=shared&pops[k]
assert pops['ref_filtered_360']=={q for q,r in refs.items() if r[2]}
assert pops['strict_337']=={q for q,r in refs.items() if r[2]==r[1]}
def avg(v):
 a=[x for x in v if x!=None]
 return sum(a)/len(a) if a else None
def group(k):
 return k.replace('_perm','').replace('_contract','')
def policy(k):
 return 'permissive' if k.endswith('_perm') or k=='drugassist' else ('contract' if k.startswith('M') else 'native')
def targets(q,clean):
 p,d,c,e,pap=refs[q]
 return {'D':c} if clean else {'D':d,'E':e,'P':pap}
def tag(q,y):
 p=refs[q][0];sim=strat.tan(p,y);same=strat.scaffold(p)==strat.scaffold(y);size=abs(strat.heavy(p)-strat.heavy(y))
 return [strat.sim_bin(sim),'retain' if same else 'change',strat.size_bin(size),'MMP-like' if sim>=.6 and size<=5 and same else 'other edit',strat.mult_bin(len(refs[q][1]))]
strata={(q,y):tag(q,y) for q,r in refs.items() for y in r[1]}
curves=[];quality=[];chemical=[];ci=[];strats=[];failures=[]
for pop,ids in pops.items():
 print(pop,len(ids),flush=True)
 ids=sorted(ids);clean=pop.startswith('ref_filtered');letter='C' if clean else 'D'
 columns=[];labels=[]
 for n in [1,5,10,20,50]:
  hits={}
  for k,score in scores.items():
   if not set(ids)<=score.keys() or n not in score[ids[0]]:continue
   x=[score[q][n] for q in ids];N=len(ids);base=dict(Panel=pop,Arm=group(k),Policy=policy(k),K=n,N=N)
   h={};extra={};hits[k]={}
   for l in targets(ids[0],clean):
    t=[targets(q,clean)[l] for q in ids]
    found=[legacy[k,q,n]&r for q,r in zip(ids,t)]
    hits[k][l]=np.array([int(bool(z)) for z in found])
    h[l]=int(sum(hits[k][l]));h[l+' rate']=h[l]/N
    extra[l+' recovered']=sum(map(len,found));extra[l+' targets']=sum(map(len,t))
    extra[l+' recall']=extra[l+' recovered']/extra[l+' targets']
    extra[l+' distinct']=len(set.union(*found))
    extra[l+' connected']=sum(bool(r['hits'][letter if l=='D' else l]) for r in x)
    if pop=='full_381' and k!='M0-Y_perm':
     old=load(M/'all_full_381_dep.json')['arms'][k]['k'][str(n)][l]
     assert h[l]==old,(k,n,l,h[l],old)
   curves.append(dict(**base,**h,**extra))
   total=N*n;valid=sum(r['valid'] for r in x)
   rawname=k.replace('_perm','')
   if rawname in ('M0-Y','M0-HSY'):rawname+='_contract'
   trace=[info[rawname,q,j] for q in ids for j in range(n) if (rawname,q,j) in info]
   unique=sum(r['unique'] for r in x)
   quality.append(dict(**base,Attempts=total,Parsed=sum(r['legacy'] for r in x)/total,Connected=valid/total,Failures=total-valid,ParserOK=avg(v[0] for v in trace) if k!='drugassist' else None,Truncated=avg(v[1] for v in trace),Copies=sum(r['copy'] for r in x)/total,Distinct=unique,Yield=unique/total,Duplicates=sum(r['dup'] for r in x)/valid if valid else None,Diversity=avg(r['div'] for r in x),DiversityN=sum(r['div']!=None for r in x),NoYield=sum(not r['unique'] for r in x),OneOnly=sum(r['unique']==1 for r in x)))
   if pop in ('full_381','shared_256') and trace and not k.endswith('_perm'):
    for status,num in collections.Counter(v[2] for v in trace).items():failures.append([pop,k,n,status,num,total])
   a=[r[letter] for r in x]
   chemical.append(dict(**base,MaxTan=avg(v[0] for v in a),Parent=avg(v[1] for v in a),Measured=sum(v[2] for v in a),PairedGain=avg(v[0]-v[1] for v in a if v[2]),Scaffold=sum(v[3] for v in a),Novel=sum(v[4] for v in a),Eligible=sum(v[5] for v in a),**{m:avg(chem[k,q,n][m] for q in ids) for m in chem[k,ids[0],n]}))
   if pop in ('full_381','shared_256','ref_filtered_360','ref_filtered_360_paired'):
    groups=defaultdict(lambda:defaultdict(set))
    for q in ids:
     for y in targets(q,clean)['D']:
      for name in strata[q,y]:groups[name][q].add(y)
    for name,qq in groups.items():
     count=sum(bool(legacy[k,q,n]&z) for q,z in qq.items())
     strats.append([pop,group(k),policy(k),n,name,len(qq),count,count/len(qq) if len(qq)>=10 else None])
  if n>10:continue
  for arm in ('M1','M2','M3'):
   for suff in ('','_perm'):
    a=arm+suff
    if a not in hits:continue
    for b in [('M0-Y' if arm=='M1' else 'M0-HSY')+(suff or '_contract'),'M1'+suff,'mol2mol','rules_frequent','rules_random']:
     if b==a:continue
     for l in hits[a]:
      av,bv=hits[a][l],hits[b][l]
      columns.append(av-bv);labels.append([pop,arm,group(b),policy(a),n,l,len(ids),len({Q[q]['paper_id'] for q in ids}),int(av.sum()),int(bv.sum()),int(sum(av>bv)),int(sum(av<bv))])
 for lab,stats in zip(labels,clustered_ci_columns([Q[q]['paper_id'] for q in ids],np.array(columns).T)):
  ci.append(lab+[float(v) for v in stats])
pickle.dump((curves,quality,chemical,ci,strats,failures),(M/'comparison.pkl').open('wb'))
