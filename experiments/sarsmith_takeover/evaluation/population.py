from pathlib import Path
import pandas as pd, json, hashlib, collections,glob
from rdkit import Chem,RDLogger
from build_e2dev import _present,_qid,_canon
from sarsmith_model.data.panels import NON_DESIGN_RELATIONSHIPS,UNSUPPORTED_PARENT_BASIS
RDLogger.DisableLog('rdApp.*')
out=Path.home()/'Documents/SARsmith/Research_20261228'
out.mkdir(exist_ok=True)
base=Path('data/covf_v93_panels_uncapped/pair_level')
sa=Path('data/covf_v93_panels_historical/SPLIT_ASSIGNMENT.json')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(sa)=='fad535588f312a56f2c08c9db29cc1ccb2affae06be5a5a8aea41d5b08f0cbd6'
a=json.load(sa.open())['assignment']
cols='pair_uid episode_uid paper_id engine parent_hash product_hash hypothesis_hash strategy_hash objective_hash population_broad population_proxy_filtered proxy_product_revealing identity_quarantined direction_basis relationship_type intent_class parent_basis hypothesis_role prompt_group_M2 plan_group duplicate_status'.split()
m=pd.read_csv(base/'manifest.csv',usecols=cols,dtype=str,keep_default_na=False).set_index('pair_uid',drop=False)
m['split']=m.paper_id.map(a)
assert m.index.is_unique and not m.split.isna().any()
# The only source fields used outside validation are administrative and eligibility flags.
raw=pd.concat([pd.read_parquet(f,columns='pair_uid paper_id reading_role checker_status use_structural ambiguous before_inferred duplicate_status'.split()).assign(cohort='gpt' if 'GPT' in f else 'claude') for f in glob.glob('data/v93_recovered_episodes/*pairs.parquet')],ignore_index=True)
print('raw',len(raw),raw.pair_uid.nunique())
gpt=set(pd.read_parquet('data/v93_recovered_episodes/CF-v93-GPT-3K_papers.parquet',columns=['paper_id']).paper_id)
primary=raw[raw.reading_role=='primary'];passed=primary[primary.checker_status=='passed']
headline=passed[(passed.cohort=='gpt')|~passed.paper_id.isin(gpt)]
print('primary,pass,headline',len(primary),len(passed),len(headline),len(set(m.index)-set(headline.pair_uid)))
raw=raw.set_index('pair_uid',drop=False)
assert raw.index.is_unique
u=raw.loc[m.index]
empty='e3b0c44298fc1c14'
def present(x):return ~x.isin([empty,'','None'])
m['query']=m.parent_hash+'|'+m.objective_hash
m.loc[~(present(m.parent_hash)&present(m.objective_hash)),'query']=''
def count(z):
 return [len(z),z.paper_id.nunique(),z.episode_uid.nunique(),z.loc[present(z['query']),'query'].nunique(),len(z.loc[present(z['query'])&present(z.product_hash),['query','product_hash']].drop_duplicates())]+[z.loc[present(z[f]),f].nunique() for f in ['product_hash','hypothesis_hash','strategy_hash']]
table=[]
def stage(name,x):
 for sp in ['train','validation','test','all']:
  z=x if sp=='all' else x[x.split==sp]
  table.append([name,sp]+count(z))
 print(name,len(x))
stage('01  Historical assignment on primary manifest',m)
keep=pd.Series(True,index=m.index)
for i,(f,label) in enumerate(zip(['parent','objective','hypothesis','strategy','product'],['X • parent','G • objective','H • hypothesis','S • strategy','Y • product']),2):
 keep &= present(m[f+'_hash']);stage('%02d  Require %s'%(i,label),m[keep])
assert keep.sum()==15462
def filt(label,mask):
 global keep
 keep &= mask
 stage(label,m[keep])
filt('07  Eligible structural comparison',u.use_structural.astype(str)=='1')
filt('08  Design relationship',~m.relationship_type.isin(NON_DESIGN_RELATIONSHIPS))
filt('09  Supported direction',m.direction_basis!='unknown')
filt('10  Unambiguous comparison',~u.ambiguous.astype(str).str.lower().isin(['true','1','1.0']))
filt('11  Identity quarantine removed',m.identity_quarantined!='True')
filt('12  Distinct parent and product',m.parent_hash!=m.product_hash)
print('broad misses',sum((m.population_broad=='True') & ~keep & m[['parent_hash','product_hash','hypothesis_hash','strategy_hash','objective_hash']].ne(empty).all(axis=1)))
filt('13  Broad • programme-text guard',m.population_broad=='True')
assert keep.sum()==13885
filt('14  Exclude post-hoc explanations',m.hypothesis_role!='post_hoc_explanation')
filt('15  Supported, explicit parent',~m.parent_basis.isin(UNSUPPORTED_PARENT_BASIS)&~u.before_inferred.astype(str).str.lower().isin(['true','1','1.0']))
filt('16  No product disclosure proxy',m.proxy_product_revealing!='True')
filt('17  Author-stated intent',m.intent_class=='author_stated_intent')
filt('18  Complete proxy • linked hypothesis gate',m.population_proxy_filtered=='True')
c=m[keep].copy()
assert c.split.value_counts().to_dict()==dict(train=9398,validation=1124,test=1967)
assert len(c)==12489 and c.prompt_group_M2.ne('').all()
v=c[c.split=='validation']
for split in ['validation','test']:
 z=c[c.split==split].reset_index(drop=True).sort_values(['prompt_group_M2','product_hash','pair_uid'])
 path=out/(split+'_manifest.csv')
 z[['split','paper_id','episode_uid','pair_uid','engine','prompt_group_M2','plan_group','parent_hash','objective_hash','product_hash','hypothesis_hash','strategy_hash']].to_csv(path,index=False)
 if split=='test':path.chmod(0o600)
pd.DataFrame(table,columns=['Cumulative filter','Split','Records','Publications','Episodes','X + G queries','Query × Y','Unique Y','Unique H','Unique S']).to_csv(out/'waterfall.csv',index=False)
print('canonical',table[-4:])
frames=[]
for pf in sorted(glob.glob('data/v93_recovered_episodes/*pairs.parquet')):
 cols='paper_id episode_uid pair_uid parent_smiles product_smiles structures_resolved null_edit use_structural duplicate_status reading_role checker_status'.split()
 valid=[p for p,s in a.items() if s=='validation']
 par=pd.read_parquet(pf,columns=cols,filters=[('paper_id','in',valid)])
 ep=pd.read_parquet(pf.replace('_pairs','_episodes'),columns=['episode_uid','objective','hypothesis_text','strategy'],filters=[('paper_id','in',valid)])
 frames.append(par.merge(ep,on='episode_uid',how='left',validate='many_to_one'))
val=pd.concat(frames).set_index('pair_uid',drop=False)
p=json.load(open('data/e2dev_panel/E2Dev_scoring_only.json'))
e2ids={i for item in p.values() for i in item['pair_uids']}
E=val.copy()
from functools import lru_cache
canon=lru_cache(None)(_canon)
def report(label,x):
 keys=(x.parent_smiles.map(canon) if label.startswith('V') else x.parent_smiles)
 mask=_present(x.parent_smiles)&_present(x.objective)
 keys=keys[mask]+'|'+x.objective[mask]
 product=x.product_smiles.map(canon) if label.startswith('V') else x.product_smiles
 refs=pd.DataFrame(dict(q=keys,y=product)).dropna().drop_duplicates()
 row=[label,'validation',len(x),x.paper_id.nunique(),x.episode_uid.nunique(),keys.nunique(),len(refs),product[_present(product)].nunique(),x.hypothesis_text[_present(x.hypothesis_text)].nunique(),x.strategy[_present(x.strategy)].nunique()]
 print(row);table.append(row)
report('E01  Historical validation • both readings',E)
for label,field,match in [('E02  Parent','parent_smiles',None),('E03  Product','product_smiles',None),('E04  Resolved','structures_resolved','1'),('E05  Non-null edit','null_edit','0'),('E06  Structural use','use_structural','1'),('E07  First occurrence','duplicate_status','first'),('E08  Goal','objective',None)]:
 E=E[_present(E[field]) if match is None else E[field].astype(str)==match];report(label,E)
E=E[E.parent_smiles.map(canon).notna()&E.product_smiles.map(canon).notna()];report('V09  RDKit valid • canonical keys from here',E)
E=E[E.parent_smiles.map(canon)!=E.product_smiles.map(canon)];report('V10  Canonically distinct',E)
E=E[_present(E.hypothesis_text)];report('V11  Hypothesis',E)
E=E[_present(E.strategy)];report('V12  Strategy • E2Dev',E)
assert set(E.index)==e2ids
def queries(r):return {_qid(canon(x.parent_smiles),x.objective) for x in r.itertuples()}
assert queries(E)==set(p)
assert all(set(t['direct'])==set(E.loc[t['pair_uids']].product_smiles.map(canon)) for t in p.values())
V=val.loc[v.index]
report('V13  Historical complete mapped to E2 keys',V)
for name,ids in [('V14  Both',set(v.index)&e2ids),('V15  E2Dev only',e2ids-set(v.index)),('V16  Canonical only',set(v.index)-e2ids)]:report(name,val.loc[sorted(ids)])
print('ID overlap',[(len(x&y),len(x-y),len(y-x)) for x,y in [(queries(V),queries(E)),(set(V.paper_id),set(E.paper_id))]])
print('V missing',V.loc[~V.index.isin(e2ids)].duplicate_status.value_counts().to_dict())
print('E outside manifest',raw.loc[sorted(e2ids-set(m.index))].groupby(['cohort','reading_role','checker_status']).size().to_dict())
print('canonical reserve overlap',len(set(v.paper_id)&set(json.load(open('data/baselines/FORCED_RESERVATION_IDS.json'))['forced_reservation_ids_all_188'])))
why={}
def assign(label,mask):
 for uid in sorted(set(m.index[mask])&e2ids-set(v.index)):why.setdefault(uid,label)
assign('Structural use',u.use_structural.astype(str)!='1')
assign('Non-design relationship',m.relationship_type.isin(NON_DESIGN_RELATIONSHIPS))
assign('Unsupported direction',m.direction_basis=='unknown')
assign('Ambiguous comparison',u.ambiguous.astype(str).str.lower().isin(['true','1','1.0']))
assign('Identity quarantine',m.identity_quarantined=='True')
assign('Other broad exclusion',m.population_broad!='True')
assign('Retrospective',m.hypothesis_role=='post_hoc_explanation')
assign('Unsupported parent',m.parent_basis.isin(UNSUPPORTED_PARENT_BASIS)|u.before_inferred.astype(str).str.lower().isin(['true','1','1.0']))
assign('Product disclosure',m.proxy_product_revealing=='True')
assign('Intent not author-stated',m.intent_class!='author_stated_intent')
assign('Other proxy exclusion',m.population_proxy_filtered!='True')
for uid in e2ids-set(m.index):
 x=raw.loc[uid]
 why[uid]='Non-primary reading' if x.reading_role!='primary' else 'Checker did not pass' if x.checker_status!='passed' else 'Claude on shared GPT paper' if x.cohort=='claude' and x.paper_id in gpt else 'Programme closure'
print('extra',collections.Counter(why.values()))
bridge=[]
for uid in sorted(set(v.index)|e2ids):
 x=val.loc[uid]
 bridge.append([uid,x.paper_id,x.episode_uid,_qid(canon(x.parent_smiles),x.objective),uid in v.index,uid in e2ids,why.get(uid,'Both' if uid in e2ids else 'E2 duplicate rule: '+str(x.duplicate_status))])
pd.DataFrame(bridge,columns=['Pair','Paper','Episode','Canonical E2 key','Historical','E2Dev','First difference']).to_csv(out/'validation_crosswalk.csv',index=False)
pd.DataFrame(table,columns=['Cumulative filter','Split','Records','Publications','Episodes','X + G queries','Query × Y','Unique Y','Unique H','Unique S']).to_csv(out/'waterfall.csv',index=False)
print('manifest digest',sha(base/'manifest.csv'))
