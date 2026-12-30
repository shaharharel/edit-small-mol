"""Validation-only matched prompt x BOS x decoding factorial, common 512 limit."""
from pathlib import Path
import json,dataclasses,itertools,hashlib
from sarsmith_eval.baselines.lm import adapters as a
from sarsmith_eval.baselines.lm.backends import HFCausalBackend
spec=a.DRUGASSIST
p=Path('/dev/shm/native-drug')
be=HFCausalBackend(str(p),checkpoint_id=spec.checkpoint.checkpoint_id,device='cuda',dtype='bfloat16',local_files_only=True)
folder=Path('factor');folder.mkdir(exist_ok=True)
for q in map(json.loads,open('validation_inputs.jsonl')):
 d=json.load(open('paired/'+q['query_id']+'.json'))
 assert d['revision']==spec.checkpoint.revision
 for native,bos,sampling in itertools.product([0,1],repeat=3):
  f=folder/(q['query_id']+f'-{native}{bos}{sampling}.json')
  if f.exists():continue
  prompt=d['native']['prompt'] if native else d['legacy'][0]['prompt'].removeprefix('<s>')
  if bos:prompt='<s>'+prompt
  ids=be.tokenizer(prompt)['input_ids']
  assert ids[0]==1 and (ids[1]==1)==bool(bos) and q['parent_smiles'] in prompt and q['goal_text'] in prompt
  cfg=dataclasses.replace(spec.decoding,max_new_tokens=512,temperature=.1 if sampling else .7,top_p=.75 if sampling else .9,source='matched validation factorial')
  rows=[]
  for seed in [20261222,20261223]:
   r=be.generate(prompt,decoding=cfg,seed=seed)
   assert not r.error,r.error
   rows.append(dict(seed=seed,**dataclasses.asdict(r)))
  tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(dict(ids=ids,prompt=prompt,revision=d['revision'],decode=cfg.as_dict(),rows=rows)));tmp.replace(f);print(f,flush=True)
