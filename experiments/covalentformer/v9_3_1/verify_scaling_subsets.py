import json, hashlib, os
D='data/covf_v93_panels_historical_safe'
F=[('frac010','train_frac010__HISTORICAL_SAFE.jsonl','58f9b55c9f611818',675),
   ('frac025','train_frac025__HISTORICAL_SAFE.jsonl','716c902108bdbaf3',1809),
   ('frac050','train_frac050__HISTORICAL_SAFE.jsonl','f5b277f2aef261bb',3673),
   ('frac100','train_frac100__HISTORICAL_SAFE.jsonl','075966a83809ded6',7569)]
nz=lambda r,k: str(r.get(k) or '').strip() not in ('','None','nan')
load=lambda p:[json.loads(l) for l in open(p) if l.strip()]
data={}
print("SUBSET VERIFICATION -- hash and row count asserted against the expected values first")
for name,fn,exp_sha,exp_rows in F:
    p=os.path.join(D,fn)
    sha=hashlib.sha256(open(p,'rb').read()).hexdigest()[:16]
    rows=load(p)
    ok_s = 'OK' if sha==exp_sha else 'MISMATCH exp %s'%exp_sha
    ok_r = 'OK' if len(rows)==exp_rows else 'MISMATCH exp %d'%exp_rows
    print("   %-8s sha %s %-22s rows %5d %s"%(name,sha,ok_s,len(rows),ok_r))
    if sha!=exp_sha or len(rows)!=exp_rows:
        raise SystemExit("   REFUSING: a subset that does not match its expectation is not verified")
    data[name]=rows
print("\nNESTING BY ROW MEMBERSHIP (pair_uid), not by row count")
order=[n for n,_,_,_ in F]
uids={n:{r['pair_uid'] for r in data[n]} for n in order}
for a,b in zip(order,order[1:]):
    missing=uids[a]-uids[b]
    print("   %-8s subset of %-8s  %s   (%d of %d rows absent from the larger)"
          %(a,b,'YES' if not missing else 'NO',len(missing),len(uids[a])))
print("\nUNIQUE SUPERVISION PER RUNG -- the rungs are nested by ROW, so these need not be proportional")
print("   %-8s %6s %10s %12s %12s %12s"%('subset','rows','% of 7569','uniq hyp M3R','% of 983','uniq prompts'))
for n in order:
    rows=data[n]
    both=[r for r in rows if nz(r,'hypothesis') and nz(r,'strategy')]
    uh=len({str(r['hypothesis']) for r in both})
    up=len({(r.get('parent_smiles'),r.get('objective')) for r in rows})
    print("   %-8s %6d %9.1f%% %12d %11.1f%% %12d"
          %(n,len(rows),100*len(rows)/7569,uh,100*uh/983,up))
