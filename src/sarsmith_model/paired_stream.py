"""Counterfactual-only stream, independent of AR cap and denominator."""
from .round2 import SEED,code,encode,padded,margin
import torch

class PairedStream:
    def __init__(self,arm,rows,pairs):
        assert arm.name in ('C1','C2')
        self.arm=arm
        self.pool={False:[],True:[]}
        self.rows={r['pair_uid']:r for r in rows}
        for p in pairs:
            if p['arm']!=arm.name:continue
            r=self.rows[p['anchor']]
            if r['partition']!='train' or not r['eligible'] or r['paper_id']!=p['paper']:
                raise ValueError("unsafe counterfactual anchor")
            if any(p[k]!=r[k] for k in 'XGHY') or p['native']!=r['S'] or p['wrong']==p['correct']:
                raise ValueError("counterfactual lineage")
            if (code(p['paper'])%5==0)!=p['heldout']:raise ValueError("publication split")
            self.pool[p['heldout']].append(p)
        if not all(self.pool.values()):raise ValueError("no independent counterfactual validation")
        self.order=None

    def sample(self,step):
        # Cycle through unique anchors before repetition. Interleave publications.
        pool=self.pool[False]
        cycle,index=divmod(step,len(pool))
        if self.order is None or self.order[0]!=cycle:
            papers={}
            for p in pool:papers.setdefault(p['paper'],[]).append(p)
            ranked=[]
            for paper,group in papers.items():
                for i,p in enumerate(sorted(group,key=lambda p:code(SEED,cycle,p['anchor']))):
                    ranked.append((i,code(SEED,cycle,paper),p))
            self.order=cycle,[p for _,_,p in sorted(ranked,key=lambda x:x[:2])]
        return self.order[1][index]

    def score(self,model,tok,p,*,weight=None):
        r=self.rows[p['anchor']]
        enc=[next(encode(tok,dict(r,S=p[k]),self.arm,'Y')) for k in ('correct','wrong')]
        products=[[i for i,l in zip(x['ids'],x['labels']) if l=='Y'] for x in enc]
        assert products[0] and products[0]==products[1]
        # No dropout noise in likelihood contrast. Evaluation mode retains gradients.
        # Keep training-mode activation checkpointing on the 40 GiB A100.
        # Only adapter dropout is nonzero on this pinned backbone.
        dropout=[m for m in model.modules() if isinstance(m,torch.nn.Dropout) and m.training]
        if model.training and getattr(model.config,"attention_dropout",0):
            raise ValueError("nonzero attention dropout in paired contrast")
        for m in dropout:m.eval()
        try:
            pos,neg=[padded(model,self.arm,[z])[0][0]['Y'].mean() for z in enc]
            loss=margin(pos,neg)
            if not torch.isfinite(loss):raise FloatingPointError("CF margin")
            # Checkpoint recomputation must see the same dropout state.
            if weight is not None:
                (weight*loss).backward()
        finally:
            for m in dropout:m.train()
        return loss,dict(anchor=p['anchor'],paper=p['paper'],correct_nll=float(pos.detach()),
            wrong_nll=float(neg.detach()),margin=float(loss.detach()),active=bool(loss.detach()>0))
