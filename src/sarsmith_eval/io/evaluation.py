"""Adapters for the released query streams and compact per-attempt JSONL."""
from collections import defaultdict
from functools import lru_cache
from types import SimpleNamespace
from pathlib import Path
import csv
import hashlib
import json
from sarsmith_eval.molkey import mol_key
from sarsmith_eval.baselines.reasoning_report import extract_field

# Exposure and provenance pins for the optional validation-only replay. No test imports.
METHODS = 'A1 A2 A3 A4 A5 A6 B1 B2 B3 B4 C1 C2 D1 D2 D3 D4 F1 F4 F5'.split()
VALIDATION_SHA = '8dcde52caa401074f67dcab968bce9dbee7631dd10cc6aacdc93729f3ca356c0'
NATIVE = ('random', 'frequent', 'Mol2Mol')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def encode(row):
    return json.dumps(row, sort_keys=True, allow_nan=False, default=lambda a: a.item(),
                      separators=(',', ':')).encode()


def records(path):
    with path.open() as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            d = json.loads(line)
            if not isinstance(d, dict):
                raise ValueError(f'{path}:{n}: expected an object')
            yield d


@lru_cache(maxsize=100000)
def key(raw):
    value = mol_key(raw)
    if not value.ok:
        raise ValueError(f'invalid reference structure {raw!r}')
    return value.key


def references(path):
    result = {}
    for r in records(path):
        q = r['query_id']
        if not isinstance(q, str) or not q or q in result:
            raise ValueError(f'duplicate or absent reference query ID {q!r}')
        paper = r['paper_id']
        if not isinstance(paper, str) or not paper.strip():
            raise ValueError(f'{q}: supply a publication cluster ID')
        parent = key(r.get('parent', r.get('parent_smiles')))
        pools = {}
        for label, alias in [('D','direct'),('E','episode'),('S','verified_series'),('P','paper')]:
            pool = r.get(label, r.get(alias, [])) or []
            if not isinstance(pool,list):
                raise ValueError(f'{q}: expected list of SMILES at {label}')
            pools[label] = {key(y) for y in pool} - {parent}
        if not pools['D']:
            raise ValueError(f'{q}: no eligible direct references')
        plans = r.get('plans', [])
        for plan in plans:
            if plan.get('Y') and key(plan['Y']) not in pools['D']:
                raise ValueError(f'{q}: plan outside direct reference set')
        result[q] = SimpleNamespace(query_id=q, paper_id=paper, parent_key=parent,
                objective=r.get('objective') or '', plans=plans, **pools)
    if not result:
        raise ValueError('empty reference set')
    return result


def reference_dict(r):
    return dict(query_id=r.query_id, paper_id=r.paper_id, parent=r.parent_key,
                objective=r.objective, plans=r.plans,
                **{k:sorted(getattr(r,k)) for k in 'DESP'})


def flat(files):
    """A record is one complete or partial query, or one indexed attempt."""
    grouped = {}
    for path in files:
        for row in records(path):
            model = row.get('model') or row.get('method') or row.get('method_id')
            q = row.get('query_id') or row.get('input', {}).get('query_id')
            if not (isinstance(model,str) and model.strip() and q):
                raise ValueError('each prediction needs a model and query_id')
            k = model,q
            if 'attempts' in row:
                if k in grouped:
                    raise ValueError(f'duplicate query {k}')
                grouped[k] = (False,row)
                continue
            if 'attempt_index' not in row:
                raise ValueError(f'{k}: attempt_index required for flat predictions')
            is_flat,d = grouped.setdefault(k,(True,dict(attempts=[],checkpoint=row.get('checkpoint'),
                budget=row.get('budget'))))
            if not is_flat or d['checkpoint']!=row.get('checkpoint') or d['budget']!=row.get('budget'):
                raise ValueError(f'{k}: mixed schemas, checkpoints or budgets')
            d['attempts'].append(row)
    for (m,q),(_,d) in sorted(grouped.items()):
        yield m,q,d,sha(encode(d)),None,'provided'


def normalize(model,q,d,ref):
    """Only positions identify draws. Never group identical text unless lineage says so."""
    doc=dict(d, model=model, query_id=q)
    given=d.get('inputs') or d.get('input') or {}
    parent=given.get('X') or given.get('parent_smiles') or d.get('parent')
    objective=given.get('G') or given.get('goal_text') or d.get('objective')
    if (parent and key(parent)!=ref.parent_key) or (objective and ref.objective and objective!=ref.objective):
        raise ValueError(f'{model} {q}: mismatched input')
    if d.get('query_id',q)!=q or given.get('query_id',q)!=q or d.get('model',model)!=model:
        raise ValueError(f'{model} {q}: mismatched prediction identity')
    doc['inputs']={'X':ref.parent_key,'G':ref.objective}
    doc.setdefault('checkpoint',None)
    indexed={}
    seen=set()
    for j,a in enumerate(d['attempts']):
        i=a.get('attempt_index',j)
        if type(i)!=int or i<0 or i in indexed or a.get('query_id',q)!=q:
            raise ValueError(f'{model} {q}: invalid or duplicate attempt at {i}')
        if a.get('attempt_id') is not None:
            if a['attempt_id'] in seen:raise ValueError(f'{model} {q}: duplicate attempt id')
            seen.add(a['attempt_id'])
        if a.get('backend_error'):
            raise ValueError(f'{model} {q}: unresolved infrastructure failure at {i}')
        if a.get('parent') and key(a['parent'])!=ref.parent_key:
            raise ValueError(f'{model} {q}: mismatched parent')
        if a.get('objective') and ref.objective and a['objective']!=ref.objective:
            raise ValueError(f'{model} {q}: mismatched objective')
        indexed[i]=dict(a,attempt_index=i,query_id=q)
    n=d.get('budget')
    if n is None:n=max(indexed,default=-1)+1
    if type(n)!=int or n<=max(indexed,default=-1) or n<1:
        raise ValueError(f'{model} {q}: invalid budget')
    if d.get('budget') is None and n!=len(indexed):
        raise ValueError(f'{model} {q}: gaps require an explicit scheduled budget')
    attempts=[indexed.get(i,dict(attempt_index=i,query_id=q,status='missing',missing=True)) for i in range(n)]
    explicit=d.get('plans') or []
    ids={}
    for j,p in enumerate(explicit):
        i=p.get('plan_index',j)
        if i in ids:raise ValueError('duplicate plan_index')
        ids[i]=p
    reasoning=bool(explicit or d.get('reasoning') or any(
        'hypothesis' in a or 'strategy' in a or
        any(extract_field(a.get('raw_text') or '',f) for f in ('hypothesis','strategy'))
        for a in attempts))
    plans={};hyp={}
    for a in attempts:
        raw=a.get('raw_text') or ''
        if not isinstance(raw,str):raise ValueError('raw_text must be a string')
        a.setdefault('status','unknown')
        if not reasoning:
            a['plan_index']=None
            continue
        i=a.get('plan_index',a['attempt_index'])
        if a.get('missing'):i='missing-'+str(a['attempt_index'])
        if i is None or (ids and i not in ids and not a.get('missing')):
            raise ValueError(f'{model} {q}: plan missing {i}')
        p=ids.get(i,a)
        h=p.get('hypothesis_index',i)
        if h is None:h=i
        fields={f:(p.get(f) if f in p else extract_field(raw,f)) or '' for f in ('hypothesis','strategy')}
        if h in hyp and hyp[h]!=fields['hypothesis']:
            raise ValueError('conflicting hypothesis lineage')
        hyp[h]=fields['hypothesis']
        if i in plans and any(plans[i][f]!=value for f,value in fields.items()):
            raise ValueError('conflicting strategy lineage')
        if i not in plans:
            plans[i]=dict(ids.get(i,{}),**fields,plan_index=len(plans),hypothesis_index=h,
                          source_index=i,ok=p.get('ok',all(fields.values())))
        a['plan_index']=plans[i]['plan_index']
    doc.update(plans=list(plans.values()),attempts=attempts)
    return doc


def campaign(base,refs):
    """Read the existing integrity-qualified registry and reuse versioned per-query scores."""
    registered=base/'validation20v2'
    sensitivity=base/'expansion17/expand-v7'
    cpu=base/'baselines-validation'
    # Do not mix superseded calibration pilots and independent v7 sensitivity streams.
    with (registered/'predictions.csv').open() as f:
        inventory=list(csv.DictReader(f))
    for r in inventory:
        m,q=r['arm'],r['query']
        if m in ('A3','F1','F4','F5'):continue
        b=Path(r['path']).read_bytes()
        d=json.loads(b)
        if sha(b)!=r['sha256'] or d['checkpoint']!=r['checkpoint']:
            raise ValueError(f'prediction digest mismatch: {m}/{q}')
        yield m,q,d,r['sha256'],Path(r['score']),'length-v5'
    for m in ('F1','F4','A3','F5'):
        folder=sensitivity/m
        receipt=folder/'study.json'
        if not receipt.exists():continue
        pilot=json.loads(receipt.read_bytes())
        if not pilot['checks']['passed']:continue
        for q in sorted(refs):
            p=folder/(q+'.json')
            if p.is_file():
                b=p.read_bytes()
                digest=sha(b)
                s=sensitivity/'scores'/m/(digest+'.json')
                if not s.exists():continue # wait for verified records only
                d=json.loads(b)
                if d['checkpoint']!=pilot['checkpoint'] or pilot['hashes'].get(q,digest)!=digest:
                    raise ValueError(f'unverified sensitivity output: {m}/{q}')
                yield m,q,d,digest,s,'suffix-v7 sensitivity'
    clean=cpu/'validation_clean_ids.txt'
    if sha(clean.read_bytes())!=json.loads((cpu/'exposure_totals.json').read_bytes())['mask_sha256']:
        raise ValueError('invalid clean mask')
    for m in NATIVE+('Mol2Mol-FT-12K','Mol2Mol-FT-Extended'):
        if not (cpu/m).exists():continue
        eligible=set(clean.read_text().splitlines()) if m.startswith('Mol2Mol') else set(refs)
        if not eligible<=set(refs):raise ValueError('invalid mask population')
        for q in sorted(eligible):
            p=cpu/m/(q+'.json')
            if not p.exists():continue
            b=p.read_bytes()
            yield m,q,json.loads(b),sha(b),None,'validation clean' if m.startswith('Mol2Mol') else 'validation'
