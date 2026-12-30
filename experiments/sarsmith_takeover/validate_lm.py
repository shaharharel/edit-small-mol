"""Validation-only readiness check. No test input accepted."""
import os,sys,hashlib,json,time,dataclasses
from pathlib import Path
import torch
from sarsmith_eval.baselines.lm import adapters as a
from sarsmith_eval.baselines.lm.backends import HFCausalBackend
from sarsmith_eval.generation.interface import Mode
from rdkit import Chem
name=sys.argv[1]
spec={'DrugAssist':a.DRUGASSIST,'Qwen3-8B':a.QWEN3,'MolOptAgent-7B':a.MOLOPT_SINGLE_TURN}[name]
p=Path(os.environ.get('SAR_MODEL','/dev/shm/sar1229/'+name))
ck=spec.checkpoint
if 'SAR_SHARD' not in os.environ and name=="DrugAssist" and not all((p/w.path).exists() for w in ck.weight_files):
 from huggingface_hub import snapshot_download
 snapshot_download(ck.repo_id,revision=ck.revision,local_dir=str(p),allow_patterns=['*.bin','*.json','*.model','*.txt'],max_workers=2)
for w in ck.weight_files:
 f=p/w.path
 assert f.stat().st_size==w.size_bytes
 h=hashlib.sha256()
 with f.open('rb') as stream:
  for block in iter(lambda:stream.read(1<<23),b''):h.update(block)
 assert h.hexdigest()==w.sha256
print('verified weights',ck.checkpoint_id,flush=True)
assert spec.decoding.do_sample
be=HFCausalBackend(str(p),checkpoint_id=ck.checkpoint_id,device='cuda',dtype='bfloat16' if torch.cuda.is_bf16_supported() else 'float16',local_files_only=True)
adapter=a.LanguageModelAdapter(spec,be)
from ordered import job
out,lines,k=job(name)
out.mkdir(parents=True,exist_ok=True)
for line in lines:
 q=json.loads(line)
 dest=out/(q['query_id']+'.json')
 if dest.exists():
  saved=json.loads(dest.read_text())
  assert saved['revision']==ck.revision and len(saved['attempts'])==k and saved['decoding']==json.loads(json.dumps(spec.decoding.as_dict()))
  continue
 query=a.GenerationQuery(mode=Mode.B,**q)
 start=time.monotonic()
 rows=adapter.run_query(query,k=k,seed=20261222)
 if any(r.backend_error for r in rows):raise RuntimeError([r.backend_error for r in rows])
 result=dict(revision=ck.revision,decoding=spec.decoding.as_dict(),attempts=[dataclasses.asdict(r) for r in rows],
             valid=sum(bool(r.product_smiles_raw and Chem.MolFromSmiles(r.product_smiles_raw)) for r in rows),
             seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
 tmp=dest.with_suffix('.tmp')
 tmp.write_text(json.dumps(result))
 tmp.replace(dest)
 print(dest,result['seconds'],result['valid'],result['peak'],flush=True)
