"""Validation-only progress probe for the existing scheduled checker."""
from pathlib import Path
import time,json
from a100_fallback import remote
def probe(host,state):
 program="""python3 - <<'END'
import pathlib,subprocess,json
P=pathlib.Path
def mb(p):return sum(x.stat().st_size for x in P(p).glob('*') if x.is_file())//1048576
def count(p):return len(list(P(p).glob('*.json')))
data={'gpu':bool(subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip())}
if P('lane-a-01').exists():
 data.update(DrugAssist_MB=max(mb('/dev/shm/native-drug'),mb('/dev/shm/sar1229/DrugAssist')),DrugAssist_files=count('lane-a-01/paired'),factor=count('lane-a-01/factor'),MolOpt_MB=mb('/dev/shm/sar1229/MolOptAgent-7B'))
if P('lane-b-expand').exists():
 data.update(frozen=count('lane-b-01/validation/M0-HSY')+count('lane-b-expand/validation/M0-HSY'),Qwen_MB=mb('/dev/shm/sar1229/Qwen3-8B'),Qwen=count('lane-qwen-01/validation/Qwen3-8B'),Qwen_long=count('qwen-long-v2/validation/Qwen3-8B'))
for tag,sub in [('a','paired'),('b','validation/M0-HSY')]:
 folder=P('long-'+tag+'-v2')
 if folder.exists():
  data['extended_'+tag]=count(folder/sub)
  if (folder/'exit').exists(): data['exit_'+tag]=(folder/'exit').read_text().strip()
print(json.dumps(data))
END"""
 data=json.loads(remote(host,program,text=True,capture_output=True).stdout)
 if len(data)==1:return None
 path=state/('baseline-'+host+'.json')
 payload=json.dumps(data)
 if not path.exists() or payload!=path.read_text():
  temp=path.with_suffix('.tmp');temp.write_text(payload);temp.replace(path)
 elif time.time()-path.stat().st_mtime>900:
  raise RuntimeError('No baseline progress in 15 min '+payload)
 return [payload]
