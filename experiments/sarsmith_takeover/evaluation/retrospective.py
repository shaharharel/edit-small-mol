"""Historical adapter for the SARsmith scoring suite. Only reads E2Dev predictions."""
from register import *
import functools,collections,itertools,pickle,statistics
from rdkit import RDLogger,DataStructs
from sarsmith_eval.scoring import metrics as met,maxtan as mt
from sarsmith_eval.baselines.reasoning_report import extract_field
import e2dev_full_table as gen, stratified_recovery as strat
import reasoning_consistency as rc,plan_vs_attempt_level as plan,structural_strategy_check as check,verify_local_edit as edit
RDLogger.DisableLog('rdApp.*')
load=lambda p:json.loads(p.read_text())
Q=load(Path('data/e2dev_panel/E2Dev_scoring_only.json'))
assert len(Q)==381
E=load(B/'E2DEV_EXPOSURE_REFERENCE_LEVEL.json')['per_query']
files={k:M/(k+'.jsonl') for k in ('M0-HSY_contract','M0-HSY_perm','M1','M1_perm','M2','M2_perm','M3','M3_perm')}
files.update({'M0-Y_contract':B/'e2dev_m0y/predictions_contract.jsonl','M0-Y_perm':M/'M0-Y_perm_sym.jsonl','mol2mol':B/'e2dev_mol2mol/predictions.jsonl','drugassist':B/'e2dev_drugassist/e2dev_drugassist_K10.jsonl','rules_frequent':B/'e2dev_rules/predictions_frequent.jsonl','rules_random':B/'e2dev_rules/predictions_random.jsonl'})
shared=set((M/'shared_256.txt').read_text().split())
def inputs():
 out={};src=[]
 for k,f in files.items():
  a=defaultdict(list);n=10 if k.startswith(('M1','M2','M3','drug')) else 50
  for x in map(json.loads,f.open()):
   q=x['query_id']
   assert x['attempt_index']==len(a[q]),(k,q,x['attempt_index'],len(a[q]))
   a[q].append(x.get('product_smiles_raw') or x.get('product_canonical') or '')
  assert set(a)==(shared if k.startswith('M2') else set(Q)) and all(len(v)==n for v in a.values())
  out[k]=dict(a)
  src.append([k,len(a),n,n*len(a),sha(f),str(f)])
 assert sum(r[3] for r in src if not r[0].endswith('_perm'))==109240
 return out,src
def cache():
 for mod,fn in [(met,'accept_generated'),(met,'mol_key'),(met,'_fp'),(gen,'scaffold'),(gen,'canon')]:
  setattr(mod,fn,functools.lru_cache(None)(getattr(mod,fn)))
 mt._fp=met._fp
def run():
 cache();streams,src=inputs()
 print('verified',src[0][:4],flush=True)
 scores={};ref={};ep=defaultdict(set)
 for q,v in Q.items():
  d=set(map(gen.canon,v['direct']));p=gen.canon(v['parent_smiles'])
  clean={x['reference_canonical'] for x in E[q]['references'] if not x['exposed']}
  assert clean<=d
  ref[q]=(p,d,clean)
  for e in v['episode_uids']:ep[e]|=d
 import pandas as pd,glob
 papers={v['paper_id'] for v in Q.values()}
 quar=set(sum(load(Path('data/covf_v93_panels/QUARANTINE.json'))['quarantined_pair_uids'].values(),[]))
 pm=defaultdict(set)
 for f in glob.glob('data/v93_recovered_episodes/*pairs.parquet'):
  for r in pd.read_parquet(f,columns='paper_id pair_uid structures_resolved null_edit product_smiles'.split(),filters=[('paper_id','in',list(papers))]).itertuples():
   if str(r.structures_resolved)=='1' and str(r.null_edit)=='0' and r.pair_uid not in quar:
    y=gen.canon(r.product_smiles)
    if y:pm[r.paper_id].add(y)
 for q,(p,d,c) in ref.items():
  v=Q[q];e=set().union(*(ep[x] for x in v['episode_uids'])) or d
  ref[q]=(p,d,c,e-{p},pm[v['paper_id']]-{p})
 for k,a in streams.items():
  scores[k]={}
  for q,attempts in a.items():
   p,d,c,e,pap=ref[q];s=met.AttemptStream(q,p,attempts)
   rows={}
   for n in (1,5,10,20,50):
    if n>len(attempts):continue
    r=met.score_query(s,{'D':d,'E':e,'P':pap},n)
    u=set(r.u_k);g=list(filter(None,map(gen.canon,attempts[:n])))
    row=dict(valid=r.n_valid,copy=r.n_parent_copies,unique=len(u),dup=r.n_valid-len(set(got.key for x in attempts[:n] if (got:=met.accept_generated(x)).ok)),div=r.internal_diversity,legacy=len(g),hits={})
    for level,t in zip('DEPC',[d,e,pap,c]):row['hits'][level]=t&u
    for tag,t in [('D',d),('C',c)]:
     if not t:continue
     if t==d and tag=='C':row[tag]=row['D'];continue
     m=mt.max_tan_at_k(s,sorted(t),n)
     sc={gen.scaffold(x) for x in t};nov=sc-{gen.scaffold(p)};gs={gen.scaffold(x) for x in g}
     row[tag]=(m.value,mt.parent_baseline_maxtan(s,sorted(t)),m.measured,int(bool(sc&gs)),int(bool(nov&gs)),int(bool(nov)))
    rows[n]=row
   scores[k][q]=rows
  print('scored',k,flush=True)
 with (M/'suite.pkl').open('wb') as f:pickle.dump((scores,ref,src),f)
if __name__=='__main__':run()
