import json, os
P={'fit_only_v3':'data/covf_v93_panels/fit_only_v3.jsonl',
   'core_safe_v2  (7,569)':'data/covf_v93_panels_historical_safe/matched_core_train_v2_scoped__HISTORICAL_SAFE.jsonl',
   'core_v2_scoped UNSAFE (9,271)':'data/covf_v93_panels_uncapped/pair_level/matched_core_train_v2_scoped.jsonl',
   'm5h_safe (18,945)':'data/covf_v93_panels_historical_safe/m5h_train_v1__HISTORICAL_SAFE.jsonl',
   'm5h_full (23,561)':'data/covf_v93_panels_uncapped/pair_level/m5h_train_v1.jsonl'}
nz=lambda r,k: str(r.get(k) or '').strip() not in ('','None','nan')
print("ELIGIBLE POOLS PER TASK -- a task's pool is its OWN required+output fields, never the panel's")
print("   M3-R target = (hypothesis, strategy)   |   M5-H / P-H target = (hypothesis)")
print("   %-32s %7s %9s %11s %11s"%('panel','rows','hyp+strat','uniq hyp M5H','uniq hyp M3R'))
for name,p in P.items():
    if not os.path.exists(p):
        print("   %-32s ABSENT"%name); continue
    rows=[json.loads(l) for l in open(p) if l.strip()]
    both=[r for r in rows if nz(r,'hypothesis') and nz(r,'strategy')]
    u_m5h=len({str(r['hypothesis']) for r in rows if nz(r,'hypothesis')})
    u_m3r=len({str(r['hypothesis']) for r in both})
    print("   %-32s %7d %9d %11d %11d"%(name,len(rows),len(both),u_m5h,u_m3r))
