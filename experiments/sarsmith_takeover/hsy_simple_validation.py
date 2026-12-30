"""Live smoke validation with the existing autonomous decoder, including malformed plans."""
import dataclasses,json,sys,torch,time
from pathlib import Path
from sarsmith_model.inference import (METHODS,PeftAdapterBackend,Query,PromptRenderer,
    decoding_for_method,resolve_decoding,decode_direct,decode_chain,KIND_CHAIN)
name=sys.argv[1]
assert name in ('M0-Y','M0-HSY','M1','M3','M5')
adapters={}
for key in {'M0-Y':[],'M0-HSY':[],'M1':['M1'],'M3':['M3-R','M3-M'],'M5':['P-H','M5-S','M3-M']}[name]:
 p=Path('selected')/key
 assert (p/'adapter_model.safetensors').stat().st_size>0
 adapters[key]=str(p.resolve())
spec=METHODS[name]
import os
be=PeftAdapterBackend(os.environ.get('SAR_MODEL','../ckpt/OpenDFM__ChemDFM-v2.0-14B'),adapters=adapters,device='cuda',dtype='bfloat16',local_files_only=True)
renderer=PromptRenderer(be.tokenizer)
decode=decoding_for_method(resolve_decoding('chemdfm_base'),spec)
assert name=='M0-HSY' and not os.environ.get('SAR_SHARD')
decode=dataclasses.replace(decode,max_new_tokens=768,source='validation only simple lines v1')
class Simple:
 def render(self,record,task):
  orig=renderer.render(record,task)
  return be.tokenizer.apply_chat_template([dict(role='user',content='Suggest one analogue for this medicinal chemistry objective. Reply in three short lines beginning Hypothesis:, Strategy:, SMILES:. Give one SMILES only on the last line.\nINPUT SMILES: '+orig.split('INPUT SMILES: ')[-1].split('<|im_end|>')[0])],tokenize=False,add_generation_prompt=True)
from ordered import job
out,lines,k=job(name)
out.mkdir(parents=True,exist_ok=True)
for line in lines:
 x=json.loads(line)
 dest=out/(x['query_id']+'.json')
 if dest.exists():
  old=json.loads(dest.read_text())
  assert len(old['attempts'])==k and old['decode']==decode.fingerprint() and old['adapters']==adapters
  continue
 q=Query(query_id=x['query_id'],parent_smiles=x['parent_smiles'],objective=x['goal_text'])
 start=time.monotonic()
 kwargs=dict(renderer=Simple(),decoding=decode,root_seed=20261222,condition_id='validation')
 if spec.kind==KIND_CHAIN:
  rows,plans,inputs=decode_chain(be,q,spec=spec,n_plans=10,n_products=2,keep_m_inputs=True,**kwargs)
  assert [a.plan_index for a in rows]==list(range(10))*2
  assert all(p.plan_id in inputs for p in plans if p.ok)
 else:
  plans,inputs=[],{}
  rows=decode_direct(be,q,spec,budget=k,**kwargs)
 assert not any(r.backend_error for r in rows+plans),[r.backend_error for r in rows+plans]
 result=dict(decode=decode.fingerprint(),adapters=adapters,attempts=[dataclasses.asdict(r) for r in rows],
   plans=[dataclasses.asdict(p) for p in plans],inputs=inputs,seconds=time.monotonic()-start,
   peak=torch.cuda.max_memory_allocated())
 tmp=dest.with_suffix('.tmp')
 tmp.write_text(json.dumps(result))
 tmp.replace(dest)
 print(dest,result['seconds'],result['peak'],flush=True)
