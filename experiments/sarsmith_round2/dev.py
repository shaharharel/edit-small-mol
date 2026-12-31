"""Bounded controlled-overfit rehearsal. One fresh process per ID."""
import os,sys,torch,time,json,shutil,random
from pathlib import Path
from sarsmith_model.backbone import build_arm
from sarsmith_model.round2 import *
from transformers import get_cosine_schedule_with_warmup
from torch.nn.utils import clip_grad_norm_
def log(**kw):print(json.dumps(kw,allow_nan=False),flush=True)
def main(arm,path,root):
 torch.manual_seed(SEED);random.seed(SEED)
 data=json.load(open('fixture.json'))
 train=data[32:48] if arm.core else data[:16]
 val=[r for r in data[16:32] if not arm.core or r['core']]
 assert all(r['partition']=='train' and r['eligible'] for r in train)
 assert all(r['partition']=='validation' for r in val)
 if arm.name[0] in 'CD':raise ValueError('requires verified pair fixture')
 adapters=['shared']+(['task'+k for k in 'HSY'] if arm.specialized else [])
 model,tok,ev=build_arm(path,adapters,arm.rank,arm.rank*2,.05,MODULES,verbose=False)
 Path('evidence.json').write_text(json.dumps(ev,default=str))
 params={k:p for k,p in model.named_parameters() if 'lora_' in k}
 assert params and all('lora_' in k or not p.requires_grad for k,p in model.named_parameters())
 head=None
 if arm.encoder:
  head=heads(model.config.hidden_size,len(train[0][arm.encoder])).cuda()
  params.update({'head.'+k:v for k,v in head.named_parameters()})
 weights=list(params.values())
 opt=torch.optim.AdamW(weights,lr=3e-5,foreach=False)
 sched=get_cosine_schedule_with_warmup(opt,1,10)
 def batch(rows):
  return [(r,x) for r in rows for x in encode(tok,r,arm,''.join(k for k in ('Y' if arm.name=='A1' else 'HSY') if r[k]))]
 tr=batch(train);va=batch(val)
 Path('mask.json').write_text(json.dumps([x for _,x in tr]))
 log(arm=arm.name,parameters=sum(p.numel() for p in weights),train=len(tr),validation=len(va))
 def run(b,update):
  model.train(update)
  den=counts([x for r,x in b]);loss={};a=0.
  opt.zero_grad(set_to_none=True)
  start=time.time()
  with torch.set_grad_enabled(update):
   for r,x in b:
    l,h=forward(model,arm,x)
    total=supervised(l,den)
    for k,z in l.items():loss[k]=loss.get(k,0.)+float(z.detach().sum())
    if head is not None and h is not None:
     aux=alignment(head(h),torch.tensor(r[arm.encoder],device='cuda'),arm.encoder)/denom(b)
     total=total+.1*aux;a+=float(aux.detach())
    if update:total.backward()
  result={k:v/(len(b) if k=='E' else den[k]-len(b) if k=='F' else den[k]) for k,v in loss.items()}
  lr=opt.param_groups[0]['lr']
  if update:
   norm=float(clip_grad_norm_(weights,1.,error_if_nonfinite=True))
   opt.step();sched.step()
  torch.cuda.synchronize()
  log(step=step,phase='update' if update else ('fixed' if b is tr else 'validation'),loss=result,align=a,lr=lr,grad=norm if update else None,seconds=time.time()-start,peak=torch.cuda.max_memory_allocated(),tokens=sum(len(x['ids']) for r,x in b))
 def denom(b):return sum(x['prefix'] is not None for _,x in b)
 step=0
 run(tr,False);run(va,False)
 for step in range(1,11):
  run(tr,True)
  if step in (5,10):run(tr,False);run(va,False)
 p=root/'latest.pt'
 assert shutil.disk_usage(root).free>5*2**30
 torch.save(dict(step=step,params={k:v.detach() for k,v in params.items()},opt=opt.state_dict(),schedule=sched.state_dict(),rng=torch.cuda.get_rng_state()),p.with_suffix('.tmp'))
 os.replace(p.with_suffix('.tmp'),p)
 saved=torch.load(p,map_location='cpu',weights_only=True)
 assert all(torch.equal(saved['params'][k],v.detach().cpu()) for k,v in params.items())
 log(checkpoint=str(p),size=p.stat().st_size)
 model.eval();model.gradient_checkpointing_disable()
 for r in [next(z for z in val if z['pattern']=='GHS'),val[0]]:
  ctx={}
  for req in (['Y'] if arm.name=='A1' else list('HSY') if arm.hier else ['HSY']):
   route(model,arm,req)
   prompt_text=prompt(tok,r,req,ctx)
   x=tok(prompt_text,add_special_tokens=False,return_tensors='pt').to('cuda')
   start=time.time()
   with torch.no_grad():out=model.generate(**x,max_new_tokens=192 if req=='Y' else 512,do_sample=True,temperature=.8,top_p=.95,top_k=0,eos_token_id=IM_END_ID,pad_token_id=151643,use_cache=True)
   tail=out[0,x.input_ids.shape[1]:]
   raw=tok.decode(tail,skip_special_tokens=False)
   log(pair=r['pair_uid'],task=req,prompt=prompt_text,raw=raw,tokens=len(tail),eos=int(tail[-1])==IM_END_ID,seconds=time.time()-start)
   if arm.hier:
    import re
    tag=FIELDS[req]
    hit=re.search('<'+tag+'>(.*?)</'+tag+'>',raw,re.S)
    if not hit:break
    ctx[req]=hit[1]
 log(done=True)
if __name__=='__main__':main(Arm(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
