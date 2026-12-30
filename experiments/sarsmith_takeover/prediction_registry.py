"""Verify persisted query documents without re-scoring them."""
from pathlib import Path
import csv,json,hashlib,zipfile,collections
base=Path.home()/'Documents/SARsmith';root=base/'final';out=root/'baseline2'
ids={x['query_id'] for x in map(json.loads,open(root/'test_XG.jsonl'))}
refs=collections.defaultdict(set)
for row in csv.DictReader(open(base/'ScientificQA/references.csv')):
 refs[row['query']].add((row['paper_id'],row['episode_uid']))
assert len(ids)==520 and set(refs)==ids
with (out/'registry-v1.tmp').open('w') as f,zipfile.ZipFile(out/'official-v1.tmp','w',zipfile.ZIP_DEFLATED,compresslevel=2) as archive:
 for folder in sorted((root/'sealed').iterdir())+[out/'legacy']:
  m='DrugAssist-v1' if folder.name=='legacy' else folder.name
  paths=sorted(folder.glob('*.json'))
  assert {p.stem for p in paths}<=ids and len(paths)==(392 if m=='DrugAssist-v1' else 520)
  for p in paths:
   data=p.read_bytes();a=json.loads(data)['attempts'];idx=[r['attempt_index'] for r in a]
   assert len(set(idx))==len(a)==20 and all(r['query_id']==p.stem for r in a)
   path=m+'/'+p.name;archive.writestr(path,data)
   print(json.dumps(dict(protocol='12K-v1',model=m,query=p.stem,references=sorted(refs[p.stem]),indices=idx,source=str(p),archive=path,sha256=hashlib.sha256(data).hexdigest())),file=f)
  print(m,len(paths),20*len(paths))
with zipfile.ZipFile(out/'official-v1.tmp') as z:assert z.testzip() is None
for fn,ext in [('official-v1','zip'),('registry-v1','jsonl')]:
 p=out/(fn+'.tmp');dest=out/(fn+'.'+ext)
 if dest.exists():raise FileExistsError(dest)
 p.rename(dest)
