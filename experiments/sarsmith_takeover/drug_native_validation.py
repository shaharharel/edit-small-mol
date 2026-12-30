"""DrugAssist single-turn validation. Never consumes test inputs."""
import time,os,json,hashlib,dataclasses
from pathlib import Path
from sarsmith_eval.baselines.lm import adapters as a
from sarsmith_eval.baselines.lm.backends import HFCausalBackend
from sarsmith_eval.generation.interface import Mode
spec=a.DRUGASSIST
assert 'SAR_SHARD' not in os.environ
def ready(p):
 return all((p/w.path).exists() and (p/w.path).stat().st_size==w.size_bytes for w in spec.checkpoint.weight_files)
roots=list(map(Path,('/dev/shm/native-drug','/dev/shm/sar1229/DrugAssist')))
while not any(map(ready,roots)):time.sleep(10)
p=next(filter(ready,roots))
for w in spec.checkpoint.weight_files:
 h=hashlib.sha256()
 with open(p/w.path,'rb') as f:
  for chunk in iter(lambda:f.read(4194304),b''):h.update(chunk)
 assert h.hexdigest()==w.sha256
print('Verified',p,flush=True)
be=HFCausalBackend(str(p),checkpoint_id=spec.checkpoint.checkpoint_id,device='cuda',dtype='bfloat16',local_files_only=True)
adapter=a.LanguageModelAdapter(spec,be)
def native(q,instruction,example):
 prompt='[INST] <<SYS>>\nYou are now working as an excellent expert in chemistry and molecule discovery. \n<</SYS>>\n\n'+instruction+' Give me only the SMILES string of the output molecule. No explanation is needed. [/INST]'
 cfg=dataclasses.replace(spec.decoding,temperature=0.1,top_p=.75,top_k=40,max_new_tokens=128 if example else 512,source='DrugAssist Gradio default sampling, validation')
 ids=be.tokenizer(prompt)['input_ids']
 assert ids[0]==be.tokenizer.bos_token_id!=ids[1]
 rows=[]
 for i in range(1 if example else 2):
  r=be.generate(prompt,decoding=cfg,seed=20261222+i)
  assert not r.error,r.error
  rows.append(dict(seed=20261222+i,**dataclasses.asdict(r)))
 return dict(prompt=prompt,ids=ids,decoding=cfg.as_dict(),attempts=rows)
for q in list(map(json.loads,open('examples.jsonl')))+list(map(json.loads,open('validation_inputs.jsonl'))):
 f=Path('paired')/(q['query_id']+'.json');f.parent.mkdir(exist_ok=True)
 if f.exists():continue
 example='instruction' in q
 instruction=q['instruction'] if example else 'How can we modify the molecule '+q['parent_smiles']+' while keeping it similar to the input molecule? '+q['goal_text']
 d=dict(revision=spec.checkpoint.revision,native=native(q,instruction,example))
 if not example:
  d['legacy']=[dataclasses.asdict(x) for x in adapter.run_query(a.GenerationQuery(mode=Mode.B,**q),k=2,seed=20261222)]
 tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(d));tmp.replace(f);print(f,flush=True)
