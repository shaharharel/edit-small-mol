"""Paper-disjoint compatibility experiments. Use no validation or test publications.
Two-by-two crossings hold text and delta marginals exactly equal by construction.
"""
import torch, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sarsmith_model.compatibility import Critic,text_features
from sarsmith_model.round2_training import Cache
from sarsmith_model.round2 import SEED,code
from wave_watch import BASE

def data(root):
    train=pd.read_parquet(root.parent/'dataset/train.parquet')
    rows={r['pair_uid']:r for r in train[train.eligible].to_dict('records')}
    c=Cache(root.parent,'descriptor')
    df=pd.read_json(root/'expansion17/pairs/reciprocal.jsonl',lines=True,dtype={'anchor':str,'donor':str,'block':str})
    banks={}
    for split in ('train','held'):
        matched=df[(df.arm=='C2') & df.same_parent & df.same_objective & (df.heldout==(split=='held'))]
        for label in ['annotated','refined']:
            records=[]
            for block,pair in matched.groupby('block'):
                assert len(pair)==2
                p,q=pair.to_dict('records')
                x,y=rows[p['anchor']],rows[q['anchor']]
                assert x['paper_id']==y['paper_id'] and x['canonX']==y['canonX']
                if label=='annotated' and (x['H'],x['S'])==(y['H'],y['S']):continue
                if c(x) is None or c(y) is None:continue
                for a,b,r in ((x,y,p),(y,x,q)):
                    context=dict(a,S=r['correct'] if label=='refined' else a['S'])
                    for other,target in [(a,1),(b,0)]:
                        records.append((text_features(context),c(other),target,r['paper']))
            if records:
                t,d,z,g=zip(*records)
                banks[split,label]=torch.stack(t),torch.stack(d),torch.tensor(z).float(),np.array(g)
    return c.dim,banks

def main(root):
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    dim,banks=data(root)
    x,d,z,g=banks['train','refined']
    assert not set(g)&set(banks['held','refined'][3])
    model=Critic(dim)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    for epoch in range(30):
        for idx in torch.randperm(len(x)).split(64):
            opt.zero_grad()
            loss=torch.nn.functional.binary_cross_entropy_with_logits(model(x[idx],d[idx]),z[idx])
            loss.backward()
            opt.step()
    model.eval().requires_grad_(False)
    results=[]
    for (split,name),(a,b,y,papers) in banks.items():
        for kind,t,delta in [('joint',a,b),('text_only',a,0*b),('delta_only',0*a,b),
            ('shuffled_delta',a,b[torch.randperm(len(b))]),('shuffled_context',a[torch.randperm(len(a))],b),
            ('matched_plan_swap',a.reshape(-1,4,a.size(-1))[:,[2,3,0,1]].reshape_as(a),b)]:
            pred=model(t,delta).sigmoid()
            diff=pred[::2]-pred[1::2]
            results.append(dict(split=split,context=name,control=kind,papers=len(set(papers)),pairs=len(diff),
                auc=roc_auc_score(y,pred),brier=float((pred-y).square().mean()),win=float((diff>0).float().mean()),
                ties=float((diff==0).float().mean()),ece=sum(float(((pred-y)*((pred*10).long().clamp(max=9)==i)).mean().abs()) for i in range(10))))
    dest=root/'expansion17'
    pd.DataFrame(results).to_csv(dest/'critic17.csv',index=False)
    torch.save(dict(state=model.state_dict(),encoder='descriptor',production=False,reason='Synthetic refinements require independent native evidence'),dest/'critic17.dev.pt')
    print(pd.DataFrame(results).query('split=="held"').round(4).to_string(index=False))
if __name__=='__main__':main(BASE)
