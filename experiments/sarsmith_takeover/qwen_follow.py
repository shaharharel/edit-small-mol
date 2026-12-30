"""Long-input Qwen validation successor. Never resend a previously saved short query."""
from a100_fallback import *
import io
rows=list(map(json.loads,(root/'validation_XG.jsonl').read_text().splitlines()))
rows=[x for x in rows if len(x['parent_smiles'])>=250]
assert len(rows)==27
s=(D/'validate_lm.py').read_text().replace('ck=spec.checkpoint',"""assert name=='Qwen3-8B' and not os.getenv('SAR_SHARD')
spec=dataclasses.replace(spec,decoding=dataclasses.replace(spec.decoding,max_new_tokens=1536,repetition_penalty=1.05,source='validation only mild repetition penalty long parents'))
ck=spec.checkpoint""")
b=io.BytesIO()
with tarfile.open(fileobj=b,mode='w') as t:
 for k,v in {'runner.py':s,'validation_inputs.jsonl':''.join(json.dumps(x)+'\n' for x in rows)}.items():
  z=tarfile.TarInfo(k);z.size=len(v.encode());t.addfile(z,io.BytesIO(v.encode()))
remote('b',"""set -eu;mkdir qwen-long-v2;cd qwen-long-v2;tar xf -;cp ../long-b-v2/ordered.py .
export PYTHONPATH=../src PATH=$HOME/miniconda3/envs/quris/bin:$PATH
(nohup bash -c 'flock -w 5400 ../../codex_gpu.lock python -Bu runner.py Qwen3-8B;echo $? >exit' </dev/null >run.log 2>&1 & echo $!)""",input=b.getvalue())
