from pathlib import Path
import json,hashlib
from sarsmith_model.data.preflight import peptide_scope_exclusions
from sarsmith_model.cli import load_records
from sarsmith_model.trainer import final_rotation,reasoning_cap1_order
d=Path.home()/'Documents/SARsmith/final/extended'
out=d.parent/'production'
out.mkdir(exist_ok=True,mode=0o700)
for split in ('train','validation'):
 rows=[json.loads(l) for l in (d/('H_'+split+'.jsonl')).open()]
 report=peptide_scope_exclusions(rows)
 assert not report['unparseable_products_not_judged']
 excluded={r['pair_uid'] for r in report['records']}
 (out/(split+'_quarantine.json')).write_text(json.dumps(report))
 for name in ('Complete','HS','H'):
  path=name+'_'+split+'.jsonl'
  lines=[l for l in (d/path).open() if json.loads(l)['pair_uid'] not in excluded]
  print(path,len(lines),flush=True)
  (out/path).write_text(''.join(lines))
  if split=='train':(out/(name+'_diag.jsonl')).write_text(''.join(sorted(lines,key=lambda s:hashlib.sha256(s.encode()).digest())[:64]))
assert (out/'HS_train.jsonl').read_bytes()==(out/'Complete_train.jsonl').read_bytes()
for task,n in [('M3-R','HS'),('M5-S','HS'),('M1','Complete'),('M3-M','Complete'),('P-H','H')]:
 x=load_records(str(out/(n+'_train.jsonl')))
 fn=reasoning_cap1_order if task=='P-H' else final_rotation
 first=fn(x,task,seed=20261222,epoch=0)
 print(task,len(first),flush=True)
(out/'SHA256SUMS').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.name!='SHA256SUMS'))
