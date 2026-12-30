"""Validation-driven maximum length override for a single method, with provenance."""
import dataclasses,runpy,sys,os,json
from pathlib import Path
from sarsmith_eval.baselines.lm import adapters as a
name=sys.argv[1]
attr={'Qwen3-8B':'QWEN3','MolOptAgent-7B':'MOLOPT_SINGLE_TURN','DrugAssist':'DRUGASSIST'}[name]
spec=getattr(a,attr)
limit=int(os.environ['SAR_TOKEN_LIMIT'])
assert limit in (384,768,1536)
if 'SAR_SHARD' in os.environ:
 policy=json.loads((Path('release')/(name+'.json')).read_text())
 assert policy['max_new_tokens']==limit
d=dataclasses.replace(spec.decoding,max_new_tokens=limit,source=spec.decoding.source+f' | 12K validation calibration, max_new_tokens={limit}')
setattr(a,attr,dataclasses.replace(spec,decoding=d))
runpy.run_path(str(Path(__file__).with_name('validate_lm.py')),run_name='__main__')
