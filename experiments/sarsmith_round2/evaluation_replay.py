"""Read-only regression replay. Never calls the generation code or accesses the test set."""
import argparse
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
import torch

from sarsmith_eval.io.evaluation import campaign, records, references, normalize, sha, encode
from sarsmith_eval.scoring.computational import evaluate


class NoGlobals(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("Historical replay only accepts builtin data containers")


def historical(root):
    with (root/'suite.pkl').open('rb') as f:
        scores, refs, paths=NoGlobals(f).load()
    for m, n, budget, count, digest, path in paths:
        if m not in ('M1','M2','M3'):
            continue
        source=root/Path(path).name
        if sha(source.read_bytes())!=digest:
            raise ValueError(source)
        groups=defaultdict(list)
        for a in records(source):
            groups[a['query_id']].append(a)
        assert len(groups)==n and n*budget==count
        for q, attempts in groups.items():
            assert len(attempts)==budget
            x,d,_,e,p=refs[q]
            r=SimpleNamespace(parent_key=x,query_id=q,paper_id=None,D=d,E=e,P=p,S=set(),objective='',plans=[])
            doc=normalize(m,q,dict(attempts=attempts),r)
            fresh=evaluate(doc,r,digest,list(scores[m][q]))
            for row in fresh['queries']:
                k=row['K']
                old=scores[m][q][k]
                audit={'valid':round(k*row['valid']),'copy':row['parent'],'dup':row['duplicates'],
                       'div':row['diversity'],'unique':row['unique']-int(row['parent']>0)}
                for col,v in audit.items():
                    assert old[col]==v,(m,q,k,col,old[col],v)
                for level in 'DEP':
                    assert old['hits'][level]==set(row['recovered_'+level]),(m,q,k,level)
        print('E2Dev',m,n,'queries',count,'slots',flush=True)


def current(root,limit):
    ref=references(root/'evaluation-v1/validation.jsonl')
    seen=Counter()
    for m,q,d,h,score,_ in campaign(root,ref):
        if not score or seen[m]>=limit:
            continue
        x=evaluate(normalize(m,q,d,ref[q]),ref[q],h,[1,2,5,10,20],root.parents[1]/'ScientificQA/encoder')
        new=json.loads(encode(x['queries']))
        old=json.loads(score.read_bytes())
        assert len(new)==len(old)==5
        for actual,expected in zip(new,old):
            for c,v in expected.items():
                if c=='direct_strata':
                    assert sorted(map(encode,v))==sorted(map(encode,actual[c])),(m,q,c)
                else:
                    assert actual[c]==v,(m,q,c,v,actual[c])
        seen[m]+=1
    assert seen
    print('validation',dict(seen),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy',type=Path)
    parser.add_argument('--campaign',type=Path)
    parser.add_argument('--per-method',type=int,default=3)
    a=parser.parse_args()
    torch.set_num_threads(2)
    if a.campaign:
        current(a.campaign,a.per_method)
    if a.legacy:
        historical(a.legacy)
