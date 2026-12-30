from meeting_snapshot import *
import official as o
import pandas as pd,functools
from rdkit import RDLogger,Chem
from rdkit.Chem import rdMolDescriptors as md
RDLogger.DisableLog('rdApp.*')
qmap={v['query_id']:v for v in map(json.loads,(F/'test_XG.jsonl').open())}
refs=json.loads((dest/'refs.json').read_text())
o.edit.localise=functools.lru_cache(20000)(o.edit.localise)
def metadata():
 papers=pd.concat([pd.read_parquet(f) for f in Path('data/v93_recovered_episodes').glob('*papers.parquet')]);papers=papers.sort_values('title').drop_duplicates('paper_id')
 return papers.set_index('paper_id').fillna('').to_dict('index')
def scan():
 rows=[]
 for m in ('M3','M5'):
  for f in sorted((P/m).glob('*.json')):
   d=json.loads(f.read_text());q=f.stem;r=refs[q];x=r['parent']
   ys=o.unpack(m,q,d)
   for i,(y,a) in enumerate(zip(ys,d['attempts'])):
    p=d['plans'][a['plan_index']];h=p.get('hypothesis') or '';s=p.get('strategy') or ''
    yy=o.met.accept_generated(y);y=yy.key if yy.ok else ''
    rec=next((l for l in 'DEP' if y in r[l]),'–')
    ed=o.edit.verify(s,x,y) if y and s else {};ch=o.check.check_one(s,x,y)['verdict'] if y and s else 'NA'
    cat=o.rc.classify('<hypothesis>'+h+'</hypothesis><strategy>'+s+'</strategy>',y,x)[0] if y else 'no product'
    rows.append(dict(id=m[-1]+q[:6]+f'{i+1:02}',model=m,query=q,paper=r['paper'],slot=i+1,plan=a['plan_index']+1,h=h,s=s,x=x,y=y,hit=rec,local=ed.get('verdict','NA'),claims=ed.get('claims',[]),verdict=ch,cat=cat,tan=o.strat.tan(x,y) if y else None,token_limit=a['hit_token_limit'],seed=a['product_rng_seed'],plan_seed=a['plan_rng_seed'],hyp_seed=p.get('hypothesis_seed'),source=str(f)))
 assert len(rows)==len({x['id'] for x in rows})
 with (dest/'cases.jsonl').open('w') as f:
  for v in rows:print(json.dumps(v),file=f)
if __name__=='__main__':scan()
