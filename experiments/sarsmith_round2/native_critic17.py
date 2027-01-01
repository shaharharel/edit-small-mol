"""Out-of-paper native annotation controls, separate from verified incompatible labels."""
import json,itertools,torch,pandas as pd,numpy as np
from wave_watch import BASE
from sarsmith_model.round2 import code,norm
from sarsmith_model.round2_training import Cache
from sarsmith_model.compatibility import Critic,text_features
from edit_pairs17 import motifs,labels
from sklearn.metrics import roc_auc_score

@torch.no_grad()
def run():
    torch.set_num_threads(2)
    o=BASE/'expansion17'
    table=pd.read_parquet(BASE.parent/'dataset/train.parquet')
    d=table[table.eligible & table[['X','G','H','S','Y']].ne('').all(axis=1)]
    d=d[d.paper_id.map(lambda p:code(p)%5==0)]
    cache=Cache(BASE.parent,'descriptor')
    model=Critic(cache.dim)
    model.load_state_dict(torch.load(o/'critic17.dev.pt',weights_only=True,map_location='cpu')['state'])
    model.eval()
    output=[]
    for (paper,parent),f in d.groupby(['paper_id','canonX']):
        if f.S.nunique()+f.H.nunique()==2:continue
        rows=f.drop_duplicates(['G','H','S','canonY']).to_dict('records')
        for a,b in itertools.combinations(rows,2):
            if a['canonY']==b['canonY'] or (a['H'],a['S'])==(b['H'],b['S']):continue
            da,db=cache(a),cache(b)
            if da is None or db is None:continue
            if any(((f.H==x['H'])&(f.S==x['S'])&(f.canonY==y['canonY'])).any() for x,y in ((a,b),(b,a))):continue
            ma,mb=motifs(a['canonY']),motifs(b['canonY'])
            reciprocal=bool(ma-mb-motifs(parent) and mb-ma-motifs(parent))
            for x,y,dx,dy in ((a,b,da,db),(b,a,db,da)):
                t=text_features(x)
                pos,alt=[float(model(t,v).sigmoid()) for v in (dx,dy)]
                output.append(dict(paper=paper,anchor=x['pair_uid'],other=y['pair_uid'],same_goal=norm(x['G'])==norm(y['G']),reciprocal=reciprocal,observed=pos,swapped=alt))
    out=pd.DataFrame(output)
    out.to_csv(o/'native_context_candidates.csv',index=False)
    for label,f in [('same parent',out),('same goal',out[out.same_goal]),('reciprocal edits',out[out.same_goal & out.reciprocal])]:
        if len(f):
            print(label,len(f),f.paper.nunique(),f.anchor.nunique(),roc_auc_score([1]*len(f)+[0]*len(f),f.observed.tolist()+f.swapped.tolist()),(f.observed>f.swapped).mean())
if __name__=='__main__':run()
