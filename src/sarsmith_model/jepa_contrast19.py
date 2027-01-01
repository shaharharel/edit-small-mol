"""D3. Publication-disjoint distractors, never label unobserved siblings as errors."""
import collections, math
import torch
import torch.nn.functional as F
from .round2 import code, norm, SEED


def context(r):
    return (r['canonX'], *(norm(r[k]) for k in 'GHS'))


def signature(t):
    return tuple(torch.round(F.normalize(t.float(),dim=0)*1e5).long().tolist())


def contrast(pred, candidates, positive, temperature=.1):
    if not 0<positive<len(candidates):raise ValueError('empty positives or distractors')
    score=F.normalize(candidates.float(),dim=-1) @ F.normalize(pred.float(),dim=0)
    z=score/temperature
    return z.logsumexp(0)-z[:positive].logsumexp(0),score


class Bank:
    def __init__(self,train,cache,size=128):
        self.size=size
        self.groups=collections.defaultdict(dict)
        self.bank=[]
        self.controls={}
        self.stats=[]
        self.parents=collections.defaultdict(list)
        self.cache=cache
        for r in sorted(train,key=lambda x:code(SEED,x['pair_uid'])):
            if r['partition']!='train' or not r['eligible']:raise ValueError('non-training bank')
            t=cache(r)
            if t is None or t.norm()<1e-7:continue
            key=signature(t)
            c=context(r)
            self.groups[c][key]=t
            self.parents[c[0]].append(t)
            self.bank.append((c,r['paper_id'],r['canonY'],key,t))
        if len(self.bank)<=size:raise ValueError('insufficient bank')
        self.mean=torch.stack([a[-1] for a in self.bank]).mean(0)
        # Linear ridge control on parent descriptors only, fitted once from training rows.
        if hasattr(cache,'lookup'):
            x=torch.tensor(cache.a[[cache.lookup[a[0][0]] for a in self.bank]],dtype=torch.float64)
            self.mu=x.mean(0)
            self.sd=x.std(0).clamp_min(1e-6)
            x=(x-self.mu)/self.sd
            y=torch.stack([a[-1] for a in self.bank]).double()-self.mean.double()
            self.ridge=torch.linalg.solve(x.T@x+torch.eye(x.size(1),dtype=x.dtype),x.T@y)

    def candidates(self,r,target,step):
        if r['partition'] not in ('train','validation'):raise ValueError('locked partition')
        c=context(r)
        positives={signature(target):target}
        if r['partition']=='train' and c[3]:
            positives.update(self.groups.get(c,{}))
        seen=set(positives)
        start=code(SEED,r['pair_uid'],step if r['partition']=='train' else 'fixed')%len(self.bank)
        neg=[]
        for i in range(len(self.bank)):
            other,paper,y,key,t=self.bank[(i+start)%len(self.bank)]
            if key in seen or paper==r['paper_id'] or y==r['canonY']:continue
            if any(u and u==v for u,v in zip(c,other)):continue
            neg.append(t)
            seen.add(key)
            if len(neg)==self.size:break
        if len(neg)!=self.size:raise ValueError('insufficient independent negatives')
        return torch.stack([*positives.values(),*neg]),len(positives)

    def loss(self,pred,r,target,step,controls=False):
        values,n=self.candidates(r,target,step)
        v=values.to(pred.device)
        loss,s=contrast(pred,v,n)
        def metrics(scores):
            # Pessimistic ties prevent perfect retrieval for a zero predictor.
            rank=1+int((scores[n:]>=scores[:n].max()).sum())
            return [int(rank<=k) for k in (1,5,10)]
        info=dict(positive_count=n,negative_count=len(v)-n,positive=float(s[:n].detach().mean()),
                  negative=float(s[n:].detach().mean()),retrieval=metrics(s.detach()),hard_count=0)
        base=0.
        if controls:
            zero,sc=contrast(self.mean,values,n)
            base=float(zero)
            info['constant']=metrics(sc)
            x=torch.tensor(self.cache.a[self.cache.lookup[r['canonX']]],dtype=torch.float64)
            parent=((x-self.mu)/self.sd@self.ridge).float()+self.mean
            info['parent']=metrics(contrast(parent,values,n)[1])
        self.stats.append(info)
        return loss,base
