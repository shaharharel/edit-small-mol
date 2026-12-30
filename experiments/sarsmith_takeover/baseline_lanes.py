import io,tarfile,json,sys
from a100_fallback import remote,root,D
h=sys.argv[1];drug=h=='a'
base=root/'baseline2';name='lane-'+h+'-01'
rows=sorted(map(json.loads,open(root/'validation_XG.jsonl')),key=lambda x:len(x['parent_smiles']))
assert len(rows)==308
rows=[rows[round(i*307/15)] for i in range(15,-1,-1)]
data={'validation_inputs.jsonl':''.join(json.dumps(x)+'\n' for x in rows),'ordered.py':(D/'ordered.py').read_text(),'fetch_weights.py':(D/'fetch_weights.py').read_text()}
if drug:run='python -Bu fetch_weights.py DrugAssist'
else:
 s=(D/'validate_chem.py').read_text()
 s=s.replace('from ordered import job',"""assert name=='M0-HSY' and not os.environ.get('SAR_SHARD')
decode=dataclasses.replace(decode,max_new_tokens=768,source='validation only simple lines v1')
class Simple:
 def render(self,record,task):
  orig=renderer.render(record,task)
  return be.tokenizer.apply_chat_template([dict(role='user',content='Suggest one analogue for this medicinal chemistry objective. Reply in three short lines beginning Hypothesis:, Strategy:, SMILES:. Give one SMILES only on the last line.\\nINPUT SMILES: '+orig.split('INPUT SMILES: ')[-1].split('<|im_end|>')[0])],tokenize=False,add_generation_prompt=True)
from ordered import job""").replace('kwargs=dict(renderer=renderer','kwargs=dict(renderer=Simple()')
 data['simple.py']=s;run='python -Bu simple.py M0-HSY'
b=io.BytesIO()
with tarfile.open(fileobj=b,mode='w') as t:
 for f,v in data.items():
  z=tarfile.TarInfo(f);z.size=len(v.encode());t.addfile(z,io.BytesIO(v.encode()))
remote(h,f"""set -eu;mkdir {name};cd {name};tar xf -
export PATH=$HOME/miniconda3/envs/quris/bin:$PATH PYTHONPATH=../src
(nohup bash -c 'exec 9>../../codex_gpu.lock; (flock -n 9 && test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" && {run});echo $? >exit' </dev/null >run.log 2>&1 & echo $! >pid)""",input=b.getvalue())
