import json
p='data/covf_v93_panels_historical_safe/m5h_train_v1__HISTORICAL_SAFE.jsonl'
rows=[json.loads(l) for l in open(p) if l.strip()]
nz=lambda r,k: str(r.get(k) or '').strip() not in ('','None','nan')
H =[r for r in rows if nz(r,'hypothesis')]
HS=[r for r in rows if nz(r,'hypothesis') and nz(r,'strategy')]
g=lambda rs: len({(r.get('parent_smiles'),r.get('objective')) for r in rs})
u=lambda rs: len({str(r['hypothesis']) for r in rs})
print("M5-H SAFE PANEL under the two eligibility rules")
print("   %-34s %8s %10s %12s"%('rule','rows','groups','uniq hyp'))
print("   %-34s %8d %10d %12d"%("hypothesis only  (M5-H's TARGET)",len(H),g(H),u(H)))
print("   %-34s %8d %10d %12d"%("hypothesis AND strategy",len(HS),g(HS),u(HS)))
print()
print("   B's preflight reports 1,836 units per epoch.")
print("   (parent,objective) groups under hyp-only  = %d"%g(H))
print("   (parent,objective) groups under hyp+strat = %d   <-- MATCHES 1,836"%g(HS))
print()
print("   IF the run is gated on hyp+strat, its REACHABLE hypothesis pool is %d, not %d."%(u(HS),u(H)))
print("   core safe v2 M3-R pool = 983, so the comparison would be %d vs 983 = %+.1f%%"
      %(u(HS),100*(u(HS)-983)/983))
print()
cov=0.279
print("   COVERAGE CROSS-CHECK against the reported 27.9%% at step 90:")
print("      27.9%% of the INTENDED %d = %.0f unique hypotheses"%(u(H),cov*u(H)))
print("      as a share of the REACHABLE %d that is %.1f%%"%(u(HS),100*cov*u(H)/u(HS)))
print("      a run gated on hyp+strat can never exceed %.1f%% of the intended pool"
      %(100*u(HS)/u(H)))
