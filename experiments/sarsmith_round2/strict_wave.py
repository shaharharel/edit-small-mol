"""Versioned continuation policy layered on the hash-pinned wave-one trainer."""
from pathlib import Path
import sys, json, argparse, random, hashlib
from dataclasses import replace
from sarsmith_model.early_stopping import EarlyStopper, EarlyStopConfig

class Strict(EarlyStopper):
    def observe(self,value,epoch,**kw):
        # Legacy inclusive >= threshold considers ties improvements at zero.
        cfg=self.cfg
        assert cfg.min_rel_improvement==0
        if self.best_value is not None and self.best_value==value:
            self.cfg=replace(cfg,min_rel_improvement=sys.float_info.min)
        try:
            record=super().observe(value,epoch,**kw)
        finally:
            self.cfg=cfg
        return record

def replay(history):
    stopper=Strict(EarlyStopConfig(max_epochs=5.,patience_epochs=1.,min_rel_improvement=0.))
    for e in history:
        if stopper.stopped_reason: raise RuntimeError("history beyond corrected stop")
        stopper.observe(e['value'],e['epoch'],is_trained=e['is_trained'])
    return stopper

def audit(path):
    ev=[e for e in map(json.loads,path.open()) if e['event']=='evaluation']
    stopper=replay([dict(value=e['common']['query_y'],epoch=e['epoch'],is_trained=e['step']>0) for e in ev])
    best=ev[stopper.best_eval_index]
    return dict(last=ev[-1]['step'],best=best['step'],loss=stopper.best_value,epoch=stopper.best_epoch,stop=stopper.stopped_reason,old=ev[-1]['status']['should_stop'])

def main(args):
    import torch
    from experiments.sarsmith_round2 import train
    out=Path(args.out)
    lineage=json.loads((out/'lineage.json').read_text())
    assert args.name in ('A4','A5','B1','B2','B3','B4') and out.name==args.name
    assert out.parent.parent.name=='strict-v1'
    class Continuation(train.Engine):
        def load(self,path,identity,latest=True):
            super().load(path,identity,latest)
            state=torch.load(path,map_location='cpu',weights_only=True)
            assert self.step>=lineage['step'] and self.best<=lineage['incumbent']
            if self.step==lineage['step']:
                assert train.digest(path)==lineage['hashes']['latest.pt']
                assert train.digest(out/'best.pt')==lineage['hashes']['best.pt']
            assert self.scheduler.last_epoch==self.step
            assert self.scheduler.get_last_lr()==[g['lr'] for g in self.opt.param_groups]
            assert torch.equal(torch.get_rng_state(),state['cpu']) and random.getstate()==state['py']
            assert torch.equal(torch.cuda.get_rng_state(),state['gpu'])
            assert all(torch.equal(p.detach().cpu(),state['params'][n]) for n,p in self.params.items())
            assert len(self.opt.state)==len(state['opt']['state'])>0
            for group,old in zip(self.opt.param_groups,state['opt']['param_groups'],strict=True):
                for param,index in zip(group['params'],old['params'],strict=True):
                    for key,val in state['opt']['state'].get(index,{}).items():
                        if torch.is_tensor(val):assert torch.equal(self.opt.state[param][key].cpu(),val)
            self.stopper=replay(self.stopper.history)
            assert self.stopper.best_value==self.best
            proof=dict(step=self.step,best=self.best,anchor=self.stopper.best_epoch,lr=self.scheduler.get_last_lr(),job=__import__('os').getenv('SLURM_JOB_ID'),policy=train.digest(Path(__file__)),stop=self.stopper.stopped_reason)
            print('VERIFIED_RESUME',proof,flush=True)
            (out/f'resume-{self.step}.json').write_text(json.dumps(proof))
    train.Engine=Continuation
    return train.main(args)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ['model','root','out','name']:ap.add_argument('--'+k,required=True)
    ap.set_defaults(mode='production')
    sys.exit(main(ap.parse_args()))
