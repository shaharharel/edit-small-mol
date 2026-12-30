from a100_fallback import *
import io
b=io.BytesIO()
with tarfile.open(fileobj=b,mode='w') as t:
 for f in ['ordered.py','validate_lm.py','fetch_weights.py']:
  v=(D/f).read_text().replace("ck={'MolOptAgent-7B'", "ck={'Qwen3-8B':a.QWEN3,'MolOptAgent-7B'").replace("ck=spec.checkpoint","""assert name=='Qwen3-8B' and not os.getenv('SAR_SHARD')
spec=dataclasses.replace(spec,decoding=dataclasses.replace(spec.decoding,max_new_tokens=768,repetition_penalty=1.05,source='validation only mild repetition penalty'))
ck=spec.checkpoint""").encode()
  z=tarfile.TarInfo(f);z.size=len(v);t.addfile(z,io.BytesIO(v))
remote('b',"""set -eu;mkdir lane-qwen-01;cd lane-qwen-01;tar xf -;cp ../lane-b-01/validation_inputs.jsonl .
export PYTHONPATH=../src PATH=$HOME/miniconda3/envs/quris/bin:$PATH
(nohup bash -c 'python -Bu fetch_weights.py Qwen3-8B && flock -w 3600 ../../codex_gpu.lock python -Bu validate_lm.py Qwen3-8B;echo $? >exit' </dev/null >run.log 2>&1 & echo $!)""",input=b.getvalue())
