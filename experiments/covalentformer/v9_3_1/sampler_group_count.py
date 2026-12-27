import json, sys, dataclasses
sys.path.insert(0,'src')
from sarsmith_model.tasks import TASK_SPECS, render_prompt_body, Record
from sarsmith_model.sampling import prompt_group_key
FIELDS={f.name for f in dataclasses.fields(Record)}
def mk(d):
    kw={k:v for k,v in d.items() if k in FIELDS}
    kw.setdefault('parent_smiles', d.get('parent_smiles'))
    kw.setdefault('objective', d.get('objective'))
    return Record(**kw)
p='data/covf_v93_panels_historical_safe/m5h_train_v1__HISTORICAL_SAFE.jsonl'
recs=[mk(json.loads(l)) for l in open(p) if l.strip()]
print("GROUP COUNT BY THE SAMPLER'S OWN KEY vs by the required-field tuple")
print("   prompt_group_key hashes the RENDERED PROMPT BODY, never an identifier tuple.")
print("   %-6s %12s %15s %22s"%('task','elig rows','SAMPLER groups','distinct required tuple'))
for task in ('P-H','M3-R'):
    req,out=TASK_SPECS[task]
    elig=[r for r in recs if all(r.get_field(f) is not None for f in req+out)]
    gk=len({prompt_group_key(r,task,'none') for r in elig})
    tup=len({tuple(r.get_field(f) for f in req) for r in elig})
    print("   %-6s %12d %15d %22d"%(task,len(elig),gk,tup))
    if gk!=tup:
        print("        -> THE SAMPLER'S GROUPS DIFFER FROM THE TUPLE COUNT by %+d"%(gk-tup))
