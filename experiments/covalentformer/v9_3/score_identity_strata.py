#!/usr/bin/env python3
"""Identity results across the four strata the lead specified, endpoint AND pair level.

Strata:
  1. BEFORE quarantine                -- every audited pair, no automated action
  2. AFTER automated quarantine       -- removing scopes dropped, BEFORE manual correction
  3. PRECISION/RECALL of the automated quarantine vs independent adjudication
  4. FINAL usable yield               -- after adjudicated corrections

A pair is VERIFIED only when BOTH endpoints are verified (lead's rule).
Auditors were blind to the frozen predictions; the join happens only here.
Rates are reported raw AND reweighted to the population, since predicted-faulty
was oversampled ~8x. Raw counts sit beside every weighted estimate.
"""
import collections, csv, glob, json, os, random, statistics

AUDIT='data/v9_3_audit200'
POP={'fresh__predicted_faulty':68,'fresh__predicted_clean':1326,
     'matched__predicted_faulty':79,'matched__predicted_clean':1548}

def sc(v):
    if isinstance(v,str): return v.strip().lower() or None
    if isinstance(v,dict):
        for k in ('verdict','value','class','label','result','overall','status'):
            if isinstance(v.get(k),str): return v[k].strip().lower()
        if isinstance(v.get('correct'),bool):
            return 'correct' if v['correct'] else 'incorrect'
    if isinstance(v,list) and v: return sc(v[0])
    return None

# ---- auditor verdicts, deduplicated to unique pairs
by=collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(AUDIT,'auditors/*/out/verdicts.json'))):
    d=json.load(open(f))
    if isinstance(d,dict):
        for k in ('verdicts','records','results'):
            if isinstance(d.get(k),list): d=d[k];break
    for r in d:
        if isinstance(r,dict) and r.get('pair_uid'): by[r['pair_uid']].append(r)

def endpoint(u,which):
    """Worst verdict across readers for one endpoint: contradicted > conflict > unverifiable > verified."""
    vals=[sc(r.get('identity_'+which)) for r in by[u]]
    vals=[v for v in vals if v]
    if not vals: return None
    for bad in ('contradicted','source_conflict','unverifiable'):
        if bad in vals: return bad
    return 'verified'

# ---- frozen automated predictions (auditors never saw these)
pred=json.load(open('data/v9_3_run/QUARANTINE_PREDICTIONS.run.frozen.json'))
REMOVING=set(pred['removing_scopes'])
scope={p['pair_uid']:p['scope'] for p in pred['predictions']}
removed={u for u,s in scope.items() if s in REMOVING}

# ---- stratum labels
strat={}
for r in csv.DictReader(open(os.path.join(AUDIT,'SAMPLE_INDEX_DO_NOT_SHIP.csv'))):
    strat[r['pair_uid']]=r['stratum']

uids=sorted(by)
print('audited unique pairs           : %d' % len(uids))
print('of those, automated REMOVED    : %d' % len([u for u in uids if u in removed]))
print('of those, other scope (kept)   : %d' % len([u for u in uids if u in scope and u not in removed]))
print('of those, no prediction at all : %d' % len([u for u in uids if u not in scope]))

def weighted(subset, ok_fn):
    """Population-weighted rate of ok_fn over subset, by stratum."""
    num=collections.Counter(); den=collections.Counter()
    for u in subset:
        s=strat.get(u)
        if not s: continue
        r=ok_fn(u)
        if r is None: continue
        den[s]+=1; num[s]+= 1 if r else 0
    if not den: return float('nan'),0,0
    tot=sum(POP.values())
    w=sum(POP[s]*(num[s]/den[s]) for s in POP if den[s])/tot*100
    return w, sum(num.values()), sum(den.values())

def report(name, subset):
    subset=[u for u in subset]
    # endpoint level
    ep_tot=ep_ver=ep_con=ep_unv=0
    for u in subset:
        for which in ('parent','product'):
            v=endpoint(u,which)
            if v is None: continue
            ep_tot+=1
            if v=='verified': ep_ver+=1
            elif v=='unverifiable': ep_unv+=1
            else: ep_con+=1
    # pair level: verified only if BOTH endpoints verified
    def pair_ok(u):
        a,b=endpoint(u,'parent'),endpoint(u,'product')
        if a is None or b is None: return None
        return a=='verified' and b=='verified'
    pv=[pair_ok(u) for u in subset]; pv=[x for x in pv if x is not None]
    w,num,den=weighted(subset,pair_ok)
    # coverage = fraction with a resolvable verdict on both endpoints
    cov=sum(1 for u in subset if endpoint(u,'parent') and endpoint(u,'product'))
    print('\n--- %s  (n=%d pairs)' % (name,len(subset)))
    print('  ENDPOINT  verified %d/%d (%.1f%%)  contradicted %d  unverifiable %d'
          % (ep_ver,ep_tot,100*ep_ver/ep_tot if ep_tot else float('nan'),ep_con,ep_unv))
    print('  PAIR      both-verified %d/%d raw (%.1f%%)   WEIGHTED %.1f%%'
          % (sum(pv),len(pv),100*sum(pv)/len(pv) if pv else float('nan'),w))
    print('  COVERAGE  both endpoints adjudicable %d/%d (%.1f%%)'
          % (cov,len(subset),100*cov/len(subset) if subset else float('nan')))
    return {'n':len(subset),'endpoint_verified':ep_ver,'endpoint_total':ep_tot,
            'endpoint_contradicted':ep_con,'endpoint_unverifiable':ep_unv,
            'pair_verified_raw':sum(pv),'pair_n':len(pv),'pair_weighted_pct':round(w,2),
            'coverage':cov}

out={}
print('\n'+'='*74)
print('STRATUM 1 -- BEFORE any automated quarantine')
out['s1_before']=report('all audited pairs', uids)

print('\n'+'='*74)
print('STRATUM 2 -- AFTER automated quarantine, BEFORE manual correction')
kept=[u for u in uids if u not in removed]
out['s2_after_auto']=report('pairs the automated layer RETAINED', kept)
out['s2_removed']=report('pairs the automated layer REMOVED', [u for u in uids if u in removed])

print('\n'+'='*74)
print('STRATUM 3 -- automated quarantine vs INDEPENDENT ADJUDICATION')
# ground truth: a pair is "should remove" if either endpoint is contradicted/conflict
def should_remove(u):
    a,b=endpoint(u,'parent'),endpoint(u,'product')
    if a is None and b is None: return None
    return any(v in ('contradicted','source_conflict') for v in (a,b) if v)
tp=fp=fn=tn=skip=0
fns=[]; fps=[]
for u in uids:
    g=should_remove(u)
    if g is None: skip+=1; continue
    p=u in removed
    if p and g: tp+=1
    elif p and not g: fp+=1; fps.append(u)
    elif not p and g: fn+=1; fns.append(u)
    else: tn+=1
prec=tp/(tp+fp) if tp+fp else float('nan')
rec=tp/(tp+fn) if tp+fn else float('nan')
print('  ground truth = either endpoint contradicted or source_conflict')
print('  TP %d   FP %d   FN %d   TN %d   (unadjudicable %d)' % (tp,fp,fn,tn,skip))
print('  PRECISION %.1f%%   RECALL %.1f%%' % (100*prec,100*rec))
print('  MISSED by the detector (FN), the ones that matter:')
for u in fns: print('      %-28s parent=%s product=%s' % (u,endpoint(u,'parent'),endpoint(u,'product')))
print('  removed though identity was fine (FP): %d' % fp)
out['s3_precision_recall']={'tp':tp,'fp':fp,'fn':fn,'tn':tn,'unadjudicable':skip,
    'precision':round(prec,4),'recall':round(rec,4),
    'false_negatives':fns,'false_positives':fps}

print('\n'+'='*74)
print('STRATUM 4 -- FINAL usable yield (automated removals + adjudicated corrections)')
final=[u for u in uids if u not in removed and not (should_remove(u) is True)]
out['s4_final']=report('retained AND not contradicted on adjudication', final)
print('\n  net: %d audited -> %d automated-removed -> %d further removed by adjudication -> %d usable'
      % (len(uids), len([u for u in uids if u in removed]), fn, len(final)))

json.dump(out, open(os.path.join(AUDIT,'IDENTITY_STRATA.json'),'w'), indent=1)
print('\nwritten: %s/IDENTITY_STRATA.json' % AUDIT)
