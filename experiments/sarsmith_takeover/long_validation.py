from a100_fallback import *
import io,concurrent.futures
base=root/'baseline2'
inputs=sorted(map(json.loads,(root/'validation_XG.jsonl').read_text().splitlines()),key=lambda x:-len(x['parent_smiles']))
assert len(inputs)==308
def launch(h):
 b=io.BytesIO();a=h=='a'
 if a:
  s=(D/'drug_native_validation.py').read_text().replace("128 if example else 512","1536 if len(q['parent_smiles'])>=250 else 512").replace("list(map(json.loads,open('examples.jsonl')))+","")
  s=s[:s.index(' if not example:')]+s[s.index(' tmp=f.with_suffix'):]
 else:
  s=(D/'hsy_simple_validation.py').read_text().replace('max_new_tokens=768','max_new_tokens=1536').replace('simple lines v1','simple lines long v2')
 files={'runner.py':s,'ordered.py':(D/'ordered.py').read_text(),'validation_inputs.jsonl':''.join(json.dumps(x)+'\n' for x in inputs if a or len(x['parent_smiles'])>=250)}
 with tarfile.open(fileobj=b,mode='w') as t:
  for name,v in files.items():
   z=tarfile.TarInfo(name);z.size=len(v.encode());t.addfile(z,io.BytesIO(v.encode()))
 remote(h,f"""set -e;mkdir long-{h}-v2;cd long-{h}-v2;tar xf -
 export PATH=$HOME/miniconda3/envs/quris/bin:$PATH PYTHONPATH=../src:../lane-a-01/deps SAR_MODEL=/mnt/covfout/sarsmith/ckpt/OpenDFM__ChemDFM-v2.0-14B
 (nohup bash -c 'flock -w 120 ../../codex_gpu.lock python -Bu runner.py {"DrugAssist" if a else "M0-HSY"};echo $? >exit' </dev/null >run.log 2>&1 & echo $!)""",input=b.getvalue())
with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(launch,'ab'))
