from meeting_snapshot import *
from exposure12k import refs12
import official as o
from rdkit import RDLogger
import pickle
RDLogger.DisableLog('rdApp.*')
cache=dest/'metrics';cache.mkdir(exist_ok=True)
import functools,multiprocessing as mp
for mod,fn in [(o.met,'accept_generated'),(o.met,'mol_key'),(o.met,'_fp'),(o.gen,'scaffold'),(o.gen,'canon'),(o.strat,'tan'),(o.edit,'localise')]:
 setattr(mod,fn,functools.lru_cache(50000)(getattr(mod,fn)))
o.mt._fp=o.met._fp
man=defaultdict(set)
for row in csv.DictReader((R/'SARsmith-12K-v1/test_manifest.csv').open()):man[row['prompt_group_M2']].add(row['paper_id'])
assert len(man)==520 and all(len(x)==1 for x in man.values())
refs=refs12()
for q,r in refs.items():
 assert r.paper_id in (None,next(iter(man[q])))
 r.paper_id=next(iter(man[q]))
assert set(refs)==set(qs)
(dest/'refs.json').write_text(json.dumps({q:dict(paper=r.paper_id,parent=r.parent_key,**{l:sorted(getattr(r,l)) for l in 'DEP'}) for q,r in refs.items()}))
panel=json.loads((dest/'snapshot.json').read_text())['panel']
clean=set((R/'SARsmith-12K-v1/sealed_clean_ids.txt').read_text().split())
print('papers',len({refs[q].paper_id for q in panel}),'clean',len(clean&set(panel)),flush=True)
training={o.gen.canon(json.loads(l)['product']) for l in (F/'production/Complete_train.jsonl').open()}
def calc(pair):
 m,q=pair
 p=P/m/(q+'.json')
 if not p.exists() or (m=='Mol2Mol' and q not in clean):return
 out=cache/(m+'_'+q+'.pkl')
 if out.exists():
  rows=pickle.loads(out.read_bytes())
  for row in rows:row['paper']=refs[q].paper_id
 else:rows=list(o.score(m,q,json.loads(p.read_text()),refs[q],training))
 assert len(rows)==5
 tmp=out.with_suffix('.part');tmp.write_bytes(pickle.dumps(rows));tmp.replace(out)
if __name__=='__main__':
 with mp.get_context('fork').Pool(7) as pool:
  for i,_ in enumerate(pool.imap_unordered(calc,[(m,q) for q in panel for m in tags])):
   if i%100==0:print(i,flush=True)
 print('scored',len(list(cache.glob('*.pkl'))))
