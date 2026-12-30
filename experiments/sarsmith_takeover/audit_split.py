from pathlib import Path
from collections import Counter
import json,pandas as pd
from sarsmith_eval.splits.sarsmith12k import *
d=Path.home()/'Documents/SARsmith/final'
bench=d.parent/'Research_20261228'/VERSION
cfg=json.loads((bench/'campaign.json').read_text())
validate_campaign(cfg)
assert digest(bench/'sealed_clean_ids.txt')==cfg['mask_sha256']
assert len(set((bench/'sealed_clean_ids.txt').read_text().split()))==428
assignment=load_historical('data/covf_v93_panels_historical/SPLIT_ASSIGNMENT.json')['assignment']
official=set(pd.read_csv(bench/'test_manifest.csv',dtype=str).paper_id)
panels={}
for p in Path('data').glob('covf_v93_panels*/**/*train*.jsonl'):
 if 'DIAGNOSTIC' in p.name:continue
 papers={json.loads(l)['paper_id'] for l in p.open()}
 panels[str(p)]=dict(Counter(assignment[x] for x in papers),official_test=len(papers & official))
for split in EXPECTED:
 p=bench/(split+'_manifest.csv')
 assert digest(p)==cfg['partitions'][split]['sha256']
 x=pd.read_csv(p,dtype=str)
 assert set(x.paper_id.map(assignment))=={split}
 assert (len(x),x.paper_id.nunique(),x.prompt_group_M2.nunique())==EXPECTED[split]
 if split=='test':continue
 for task in ('Complete','HS','H'):
  rows=list(map(json.loads,(d/'production'/(task+'_'+split+'.jsonl')).open()))
  assert all(assignment[r['paper_id']]==split for r in rows)
  if task=='Complete':assert {r['pair_uid'] for r in rows}<=set(x.pair_uid)
assert digest(d/'production/Complete_train.jsonl')==digest(d/'production/HS_train.jsonl')
(d/'prior_panels.json').write_text(json.dumps(panels,indent=2))
print({k:v for k,v in panels.items() if v.get('test')})
