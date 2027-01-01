"""Held out of paired supervision only. Publications can appear in the AR stream."""
import sys,torch,json,os
from pathlib import Path
root=Path(sys.argv[1])
sys.path.insert(0,str(root))
from dev17 import Arm,pd,digest,build_arm,MODULES
from sarsmith_model.paired_stream import PairedStream
name=sys.argv[2]
assert name in ('C1','C2')
arm=Arm(name,'A5')
file=root/(name+'-v1')/'latest.pt'
state=torch.load(file,map_location='cpu',weights_only=True)
identity=state['identity']
assert state['step']==112 and identity['arm']==name
assert all(digest(root/k)==v for k,v in identity['files'].items())
assert digest(root/'reciprocal.jsonl')==identity['aux']
assert digest(root/'dataset/SHA256SUMS')==identity['data']
train=pd.read_parquet(root/'dataset/train.parquet')
pairs=PairedStream(arm,train[train.eligible].to_dict('records'),[json.loads(l) for l in (root/'reciprocal.jsonl').read_text().splitlines()])
model,tok,_=build_arm(sys.argv[3],['shared'],32,64,.05,MODULES,verbose=False)
model.eval()
params={n:p for n,p in model.named_parameters() if 'lora_' in n}
assert params.keys()==state['params'].keys()
out=root/(name+'-margin-audit')/digest(file)
out.mkdir(parents=True,exist_ok=True)
with torch.no_grad():
    for k,p in params.items():p.copy_(state['params'][k])
    for i,r in enumerate(pairs.pool[True]):
        f=out/(r['anchor']+'.json')
        if f.exists():continue
        loss,item=pairs.score(model,tok,r)
        tmp=f.with_suffix('.tmp')
        tmp.write_text(json.dumps(item,allow_nan=False))
        os.replace(tmp,f)
        if i%10==0:print(i+1,len(pairs.pool[True]),flush=True)
