from retrospective import *
import shuffled_query_control as sc,objective_conditioning as oc,chemical_error_analysis as ce
import sys
from multiprocessing import Pool
def controls(args):
 idx,pop=args
 mod=(sc,oc,ce)[idx]
 for name in ['mol','canon','fp','scaf','scaffold','stereo_centres','descr']:
  if hasattr(mod,name):setattr(mod,name,functools.lru_cache(None)(getattr(mod,name)))
 a=['--panel',str(M/('control_'+pop+'.json')),'--panel-name',pop,'--k','10','--out',str(M/('control_'+mod.__name__+'_'+pop+'.json'))]
 for k,p in files.items():
  if mod==oc and k.startswith('M') and not k.endswith('_perm'):continue
  if k.startswith('M2') and pop=='full':continue
  a+=['--arm',k+'='+str(p)]
 if mod==oc:a+=['--null-arm','rules_frequent']
 sys.argv=['run']+a
 if mod!=oc:
  mod.main()
 else:
  # This source file is a pinned input to the historical reasoning panel.
  import contextlib,io
  buffer=io.StringIO()
  with contextlib.redirect_stdout(buffer):mod.main()
  count=int(re.search(r'MATCHED population scored by every arm: (\d+)',buffer.getvalue()).group(1))
  target=Path(a[a.index('--out')+1]);doc=load(target)
  doc['n_common']=count
  target.write_text(json.dumps(doc))
def measure():
 cache();streams,_=inputs()
 scores,refs,_=pickle.load((M/'suite.pkl').open('rb'))
 train={gen.canon(json.loads(x)['product']) for x in open('data/covf_v93_panels/fit_only_v3.jsonl')}
 result=[];pair=[]
 for label,ids in [('full',set(Q)),('shared',shared)]:
  ids=sorted(ids)
  for n in [1,5,10,20,50]:
   vals={};hit={};nov={};pv={}
   for k,a in streams.items():
    if not set(ids)<=a.keys() or len(a[ids[0]])<n:continue
    vals[k]=[];hit[k]={};nov[k]=[]
    for q in ids:
     p,d=refs[q][:2];v=met.AttemptStream(q,p,a[q])
     r=met.score_query(v,{'D':d},n,training_keys=train)
     hit[k][q]=r.hit['D'];nov[k].append(r.training_novelty)
     vals[k].append(mt.max_tan_at_k(v,sorted(d),n))
     pv[q]=mt.parent_baseline_maxtan(v,sorted(d))
   missed=set(mt.all_miss_mask(hit))
   for k,t in vals.items():
    summ=mt.aggregate_maxtan(t);gain=mt.paired_gain_over_parent(t,pv)
    miss=mt.paired_gain_over_parent([r for r in t if r.query_id in missed],pv)
    novelty=[v for v in nov[k] if v!=None]
    result.append([label,k,n,len(ids),len(novelty),statistics.mean(novelty) if novelty else None,summ['n_nonidentical_score_1'],gain['mean_maxtan'],gain['mean_parent_baseline'],gain['mean_gain'],gain['n_below_parent'],len(missed),miss['mean_gain']])
    if n==10 and k in ['M1_perm','M2_perm','M3_perm']:
     for b in ['M1_perm','M0-HSY_perm','M0-Y_perm','mol2mol','rules_frequent','rules_random']:
      if b==k:continue
      z=mt.paired_measured(t,vals[b])
      pair.append([label,k,b,len(ids),z['n_paired'],z['excluded_a_produced_nothing'],z['excluded_b_produced_nothing'],statistics.mean(z['a_values']),statistics.mean(z['b_values'])])
 json.dump([result,pair],(M/'maxtan_extra.json').open('w'))
if __name__=='__main__':
 for label,ids in [('full',set(Q)),('shared',shared)]:
  json.dump({q:v for q,v in Q.items() if q in ids},(M/('control_'+label+'.json')).open('w'))
 with Pool(5) as pool:
  work=pool.map_async(controls,itertools.product(range(3),['full','shared']))
  measure();work.get()
