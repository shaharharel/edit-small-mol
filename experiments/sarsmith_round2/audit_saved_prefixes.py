"""Independent aggregation audit using saved standardized identities. No scoring imports."""
import json, math, sys
from collections import defaultdict, Counter
from pathlib import Path

def check(root):
    def stream(name):
        with (root/(name+'.jsonl')).open() as f:
            for line in f: yield json.loads(line)
    refs={r['query_id']:r for r in stream('references')}
    groups=defaultdict(list)
    for a in stream('attempts'):
        groups[a['model'],a['query']].append((a['attempt_index'],a['canonical'],a['valid'],a['parent_copy']))
    errors=Counter()
    checked=Counter()
    observed=set()
    for r in stream('queries'):
        k=r['K']
        key=r['model'],r['query']
        assert (*key,k) not in observed
        observed.add((*key,k))
        ref=refs[key[1]]
        attempts=sorted(groups[key])[:k]
        assert len(attempts)==k and len(set(t[0] for t in attempts))==k
        valid=[s for _,s,v,_ in attempts if v]
        products=set(valid)
        nonparent={s for _,s,v,copy in attempts if v and not copy}
        vals={'valid':len(valid)/k,'unique':len(products),'yield_nonparent':len(nonparent)/k}
        for scope in 'DESP':
            target=set(ref.get(scope) or [])
            if not target:continue
            matches=nonparent & target
            vals['hit_'+scope]=int(bool(matches))
            vals['recall_'+scope]=len(matches)/len(target)
        for metric,value in vals.items():
            checked[metric]+=1
            if r.get(metric) is None or not math.isclose(value,r[metric],abs_tol=1e-11):
                errors[metric]+=1
    report=dict(groups=len(groups),prefixes=len(observed),checks=checked,discrepancies=errors)
    print(json.dumps(report))
    if errors:raise SystemExit(1)
if __name__=='__main__':check(Path(sys.argv[1]))
