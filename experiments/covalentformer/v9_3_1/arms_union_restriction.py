import json, sys, dataclasses, itertools
sys.path.insert(0,'src')
from sarsmith_model.tasks import TASK_SPECS, Record
from sarsmith_model.sampling import prompt_group_key
F={f.name for f in dataclasses.fields(Record)}
mk=lambda d: Record(**{k:v for k,v in d.items() if k in F})
recs=[mk(json.loads(l)) for l in
      open('data/covf_v93_panels_historical_safe/m5h_train_v1__HISTORICAL_SAFE.jsonl') if l.strip()]
TRAINED='P-H'
print("shared_episodes() keeps a row only if it carries EVERY field required or output by EVERY")
print("arm in `arms` -- a UNION across arms, not the fields of the task being trained.")
print("Which `arms` value yields the preflight's 1,836 groups for P-H?\n")
print("   %-34s %8s %10s %12s"%('arms (union need)','rows kept','P-H groups','uniq hyp'))
cands=[('P-H',),('P-H','M3-R'),('M1','M2','M3-R','M3-M'),('P-H','M5-S'),('M3-R',),
       ('P-H','P-S'),('M2',),('P-H','M3-M')]
for arms in cands:
    need=set()
    for t in arms:
        need.update(TASK_SPECS[t][0]); need.update(TASK_SPECS[t][1])
    kept=[r for r in recs if all(r.get_field(f) is not None for f in need)]
    g=len({prompt_group_key(r,TRAINED,'none') for r in kept}) if kept else 0
    uh=len({r.get_field('hypothesis') for r in kept if r.get_field('hypothesis')})
    mark='   <-- 1836' if g==1836 else ''
    print("   %-34s %8d %10d %12d%s"%(','.join(arms),len(kept),g,uh,mark))
