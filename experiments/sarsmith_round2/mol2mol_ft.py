"""Validation-only fine-tuning of the REINVENT4 MMP prior on supplied directed pairs."""
import argparse,dataclasses,fcntl,hashlib,json,os,signal,time,sys
from pathlib import Path
import pandas as pd
import torch
from reinvent.models.transformer.core.dataset.paired_dataset import PairedDataset
from reinvent.runmodes.TL.configurations import LambdaLRConfiguration
from sarsmith_eval.adapters.sequence_based import Mol2MolAdapter
from sarsmith_eval.generation.interface import GenerationQuery,Mode

SEED=20261222
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):
    t=p.with_suffix('.part')
    if p.suffix=='.pt':torch.save(obj,t)
    else:t.write_text(json.dumps(obj,allow_nan=False))
    os.replace(t,p)

def dataset(a,f,digest):
    assert sha(f)==digest
    z=pd.read_csv(f,keep_default_na=False)
    d=PairedDataset(z.Xs.tolist(),z.Ys.tolist(),a.vocabulary,a.tokenizer)
    assert len(d)==len(z)>0
    return d

def run(root,arm,out,stage,device):
    start=time.monotonic()
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    if stage!='cpu' and device!='cuda':raise ValueError('GPU required')
    out.mkdir(exist_ok=True,parents=True)
    lock=(out/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    interrupt=[]
    signal.signal(signal.SIGUSR1,lambda *_:interrupt.append(True))
    cfg=json.loads((root/'datasets.json').read_bytes())
    prior=Mol2MolAdapter(device=device)
    assert prior.verify_prior()['matches']
    adapter=prior.load()
    net=adapter.network
    lr=LambdaLRConfiguration()
    size=net.encoder.layers[0].self_attn.linears[0].in_features
    opt=torch.optim.Adam(net.parameters(),lr=lr.lr,betas=(lr.beta1,lr.beta2),eps=lr.eps,capturable=device=='cuda')
    def rate(step):
        t=max(1,step)
        return lr.factor/1e-4*size**-.5*min(t**-.5,t*lr.warmup**-1.5)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,rate)
    spec=dict(prior=prior.verify_prior()['sha256'],arm=arm,data=sha(root/'datasets.json'),inputs=sha(root/'queries.json'),runner=sha(Path(__file__)),stage=stage,lr=vars(lr),batch=50,seed=SEED)
    train,val=[dataset(adapter,root/(n+'.csv'),cfg['summary'][n]['sha256']) for n in (arm,'validation')]
    def loader(d,epoch):
        return torch.utils.data.DataLoader(d,batch_size=50,shuffle=epoch>0,generator=torch.Generator().manual_seed(SEED+epoch),collate_fn=PairedDataset.collate_fn)
    def nll(b):
        tensors=[v.to(device) for v in (b.input,b.input_mask,b.output,b.output_mask)]
        return adapter.model.likelihood(*tensors).reshape(-1)
    @torch.no_grad()
    def evaluate(d):
        net.eval()
        v=torch.cat([nll(b).cpu() for b in loader(d,0)])
        assert len(v)==len(d) and torch.isfinite(v).all()
        return v.mean().item()
    qa=stage!='production'
    if qa:
        train=torch.utils.data.Subset(train,torch.randperm(len(train),generator=torch.Generator().manual_seed(SEED))[:100 if stage=='cpu' else 600].tolist())
        val=torch.utils.data.Subset(val,torch.randperm(len(val),generator=torch.Generator().manual_seed(SEED))[:50 if stage=='cpu' else 150].tolist())
    # The upstream collator is used for subsets too.
    def restore():
        r=torch.load(out/'latest.pt',map_location='cpu',weights_only=True)
        assert r['spec']==spec
        net.load_state_dict(r['net']);opt.load_state_dict(r['opt']);sched.load_state_dict(r['sched'])
        torch.set_rng_state(r['cpu_rng'])
        if device=='cuda':torch.cuda.set_rng_state(r['cuda_rng'])
        return r['history']
    if (out/'latest.pt').exists():history=restore()
    else:
        history=[dict(epoch=0,step=0,validation=evaluate(val),seconds=time.monotonic()-start)]
        print(history[0],flush=True)
    max_epochs=2 if qa else 50
    while history[-1]['epoch']<max_epochs:
        epoch=history[-1]['epoch']+1;best=min(history,key=lambda h:h['validation'])
        if not qa and epoch-1-best['epoch']>=5:break
        tick=time.monotonic();net.train();total=0;count=0;step=history[-1]['step']
        for batch in loader(train,epoch):
            opt.zero_grad(set_to_none=True)
            loss=nll(batch).mean()
            loss.backward()
            gn=torch.nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True)
            assert gn>0 and torch.isfinite(loss)
            opt.step();sched.step()
            total+=loss.item()*len(batch);count+=len(batch);step+=1
            with (out/'updates.jsonl').open('a') as f:print(json.dumps(dict(epoch=epoch,step=step,nll=loss.item(),grad=gn.item(),next_lr=sched.get_last_lr()[0],examples=count)),file=f)
            if count==len(batch):print(arm,step,loss.item(),gn.item(),flush=True)
        v=evaluate(val)
        history.append(dict(epoch=epoch,step=step,validation=v,train=total/count,seconds=time.monotonic()-tick,peak=torch.cuda.max_memory_allocated() if device=='cuda' else 0))
        print(history[-1],flush=True)
        save(out/f'epoch-{epoch}.pt',dict(spec=spec,net=net.state_dict(),epoch=epoch))
        save(out/'latest.pt',dict(spec=spec,net=net.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if device=='cuda' else None,history=history))
        save(out/'curve.json',history)
        if qa:
            history=restore()
            assert abs(evaluate(val)-v)<1e-4
        if interrupt:return 75
    winner=history[-1] if qa else min(history,key=lambda h:h['validation'])
    if winner['epoch']==0:
        save(out/'selection.json',dict(winner=winner,prior_wins=True));return 0
    p=out/('epoch-%s.pt'%winner['epoch'])
    net.load_state_dict(torch.load(p,map_location=device,weights_only=True)['net']);net.eval()
    fingerprint=sha(p)
    assert abs(evaluate(val)-winner['validation'])<1e-3
    select=dict(winner=winner,checkpoint=fingerprint,spec=spec)
    save(out/'selection.json',select)
    queries=json.loads((root/'queries.json').read_bytes());assert len(queries)==256
    if qa:
        queries.sort(key=lambda x:len(x['parent_smiles']))
        queries=[queries[i] for i in ([0] if stage=='cpu' else [0,60,128,210,255])]
    folder=out/'predictions';folder.mkdir(exist_ok=True)
    for x in queries:
        q=GenerationQuery(x['query_id'],Mode.A,x['parent_smiles']);path=folder/(q.query_id+'.json')
        if path.exists():
            prev=json.loads(path.read_bytes());assert prev['checkpoint']==fingerprint and len(prev['attempts'])==20
            continue
        tick=time.monotonic()
        attempts=[dict(dataclasses.asdict(r),checkpoint=fingerprint) for r in prior.run(q,k=20,seed=SEED,condition_id='direct')]
        assert len(attempts)==20
        if all(t['status']=='error' for t in attempts):raise RuntimeError(str(attempts[0]))
        save(path,dict(input=x,checkpoint=fingerprint,seed=SEED,attempts=attempts,seconds=time.monotonic()-tick,implementation=spec))
        if interrupt:return 75
    save(out/'done.json',dict(**select,queries=len(queries),seconds=time.monotonic()-start))
    return 0
if __name__=='__main__':
    root,arm,out,stage=sys.argv[1:]
    assert arm in ('12K','Extended') and stage in ('cpu','qa','production')
    sys.exit(run(Path(root),arm,Path(out),stage,'cpu' if stage=='cpu' else 'cuda'))
