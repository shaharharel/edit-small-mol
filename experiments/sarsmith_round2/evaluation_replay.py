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
                # Stored direct diagnostics use a positional tuple. Legacy
                # ineligible alternative-scaffold Hit entries used a dummy 0.
                value,base,measured,scaffold,alt_hit,eligible = old['D']
                assert row['max_tan']==value and row['parent_baseline']==base,(m,q,k,'max_tan')
                assert measured==(not row['max_tan_failed']),(m,q,k,'measured')
                assert row['scaffold']==scaffold,(m,q,k,'scaffold')
                assert row['novel_scaffold']==(alt_hit if eligible else None),(m,q,k,'alternative')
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



def cpu_receipts(root, output):
    """Compare unified native-method metrics against complete validation receipts."""
    methods = {"random": 308, "frequent": 308, "Mol2Mol": 256}
    scored = {}
    for row in records(output / "queries.jsonl"):
        if row["model"] not in methods:
            continue
        k = row["model"], row["query"], row["K"]
        if k in scored:
            raise ValueError(f"Duplicate score {k}")
        scored[k] = row
    for method, count in methods.items():
        if sum(k[0] == method for k in scored) != count * 5:
            raise ValueError(f"Incomplete native-method coverage for {method}")
        maximum = 0.0
        unknown = 0
        for old in records(root / "baselines-validation" / (method + ".jsonl")):
            k = method, old["query"], old["K"]
            row = scored.pop(k)
            for field, value in old.items():
                got = row["sha" if field == "prediction_sha256" else field]
                if value == got:
                    continue
                if field == "truncated" and not row["truncation_observed"] and got is None and value == 0:
                    unknown += 1
                    continue
                if type(value) is float and type(got) is float:
                    err = abs(value - got)
                    maximum = max(maximum, err)
                    if err <= 5.01e-11:  # historical pandas.to_json, ten decimal places
                        continue
                raise ValueError((k, field, value, got))
        print(method, count, "expected streams, maximum rounding error", maximum,
              "prefixes lacking truncation telemetry", unknown)
    if scored:
        raise ValueError("Unmatched CPU receipts")


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy',type=Path)
    parser.add_argument('--campaign',type=Path)
    parser.add_argument('--cpu-output',type=Path,help='Check complete native receipts with --campaign')
    parser.add_argument('--per-method',type=int,default=3)
    a=parser.parse_args()
    torch.set_num_threads(2)
    if a.campaign:
        if a.cpu_output:
            cpu_receipts(a.campaign, a.cpu_output)
        else:
            current(a.campaign,a.per_method)
    if a.legacy:
        historical(a.legacy)
