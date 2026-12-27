import json, os, glob
nz=lambda r,k: str(r.get(k) or '').strip() not in ('','None','nan')
P={}
for pat in ('data/covf_v93_panels/*.jsonl','data/covf_v93_panels_historical_safe/*.jsonl',
            'data/covf_v93_panels_uncapped/pair_level/*.jsonl'):
    for p in glob.glob(pat): P[p]=None
TARGET=1836
print("SEARCHING FOR A GROUPING THAT YIELDS %d UNITS -- all panels, many keys"%TARGET)
print("   (M5-H / P-H target = hypothesis, so eligibility requires a non-empty hypothesis)")
hits=[]
for p in sorted(P):
    try: rows=[json.loads(l) for l in open(p) if l.strip()]
    except Exception: continue
    if not rows: continue
    elig_h=[r for r in rows if nz(r,'hypothesis')]
    elig_hs=[r for r in rows if nz(r,'hypothesis') and nz(r,'strategy')]
    keys={
      'rows':len(rows),
      'rows_elig_H':len(elig_h),
      'rows_elig_HS':len(elig_hs),
      '(parent,obj) all':len({(r.get('parent_smiles'),r.get('objective')) for r in rows}),
      '(parent,obj) eligH':len({(r.get('parent_smiles'),r.get('objective')) for r in elig_h}),
      '(parent,obj) eligHS':len({(r.get('parent_smiles'),r.get('objective')) for r in elig_hs}),
      'parent only eligH':len({r.get('parent_smiles') for r in elig_h}),
      'parent only all':len({r.get('parent_smiles') for r in rows}),
      '(parent,obj,hyp) eligH':len({(r.get('parent_smiles'),r.get('objective'),str(r.get('hypothesis'))) for r in elig_h}),
      'uniq hyp eligH':len({str(r['hypothesis']) for r in elig_h}),
      'papers':len({r.get('paper_id') for r in rows}),
      'plans':len({r.get('plan_id') for r in rows if r.get('plan_id')}),
    }
    for k,v in keys.items():
        if abs(v-TARGET)<=3:
            hits.append((p.split('/')[-1],k,v))
    if 'm5h' in p or 'core_train_v2' in p:
        print("\n   %s  (%d rows)"%(p.split('/')[-1][:62],len(rows)))
        for k,v in keys.items(): print("      %-26s %7d%s"%(k,v,'   <-- %d'%TARGET if abs(v-TARGET)<=3 else ''))
print("\n   EXACT/NEAR MATCHES for %d across every panel and key tried:"%TARGET)
if hits:
    for f,k,v in hits: print("      %-54s %-26s %d"%(f,k,v))
else:
    print("      NONE. No grouping of any panel reproduces it -- reporting that rather than guessing.")
