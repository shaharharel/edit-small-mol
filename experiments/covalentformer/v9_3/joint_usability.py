#!/usr/bin/env python3
"""Population-weighted JOINT usability with paper-clustered CIs -- the decisive number.

Joint usable = a pair that simultaneously passes every quality requirement:
  identity (BOTH endpoints verified) AND applicability AND faithfulness
  AND attribution AND structural consistency AND no numeric defect.

Reported separately for fresh / matched, and before / after automated quarantine.
Predicted-faulty was oversampled ~8x, so each rate is reweighted to the population.
CIs are a cluster bootstrap over PAPERS (records within a paper are not independent).
Leakage is reported alongside as a CLASSIFICATION, never folded into usability --
the lead's standing instruction is to classify product-revealing records, not suppress them.
"""
import collections, csv, glob, json, os, random, statistics

AUDIT='data/v9_3_audit200'
POP={'fresh__predicted_faulty':68,'fresh__predicted_clean':1326,
     'matched__predicted_faulty':79,'matched__predicted_clean':1548}

def sc(v):
    if isinstance(v,bool): return str(v).lower()
    if isinstance(v,(int,float)): return str(v)
    if isinstance(v,str): return v.strip().lower() or None
    if isinstance(v,dict):
        for k in ('verdict','value','class','label','result','overall','status'):
            if isinstance(v.get(k),str): return v[k].strip().lower()
        if isinstance(v.get('correct'),bool):
            return 'correct' if v['correct'] else 'incorrect'
    if isinstance(v,list) and v: return sc(v[0])
    return None

by=collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(AUDIT,'auditors/*/out/verdicts.json'))):
    d=json.load(open(f))
    if isinstance(d,dict):
        for k in ('verdicts','records','results'):
            if isinstance(d.get(k),list): d=d[k];break
    for r in d:
        if isinstance(r,dict) and r.get('pair_uid'): by[r['pair_uid']].append(r)

BAD={'applicability':{'different_modification','insufficient_evidence'},
 'attribution':{'incorrect','wrong','false','ambiguous'},
 'identity_parent':{'contradicted','source_conflict','unverifiable'},
 'identity_product':{'contradicted','source_conflict','unverifiable'},
 'structural_consistency':{'extra_change','no_change','wrong_change','unresolvable'},
 'faithfulness':{'overstated','unsupported'}}   # retrospective handled separately

def numbad(u):
    for r in by[u]:
        nc=r.get('numeric_check')
        if isinstance(nc,dict):
            if any(sc(v) in ('false','incorrect','wrong') for v in nc.values()): return True
        elif sc(nc) in ('false','incorrect','wrong'): return True
    return False

def usable(u, count_retro_as_fail=False):
    """None when the record cannot be adjudicated on an axis we require."""
    for ax,bs in BAD.items():
        vals=[sc(r.get(ax)) for r in by[u]]; vals=[v for v in vals if v]
        if not vals: return None
        if any(v in bs for v in vals): return False
    if count_retro_as_fail:
        if any(sc(r.get('faithfulness'))=='retrospective' for r in by[u]): return False
    if numbad(u): return False
    return True

strat={}; paper={}
for r in csv.DictReader(open(os.path.join(AUDIT,'SAMPLE_INDEX_DO_NOT_SHIP.csv'))):
    strat[r['pair_uid']]=r['stratum']; paper[r['pair_uid']]=r['pair_uid'].split('/')[0]

pred=json.load(open('data/v9_3_run/QUARANTINE_PREDICTIONS.run.frozen.json'))
REM=set(pred['removing_scopes'])
removed={p['pair_uid'] for p in pred['predictions'] if p['scope'] in REM}

def wrate(subset, fn, pop=None):
    """Weight within the given population only.

    A cohort rate MUST be weighted against that cohort's own strata, not the whole
    corpus: weighting a fresh-only subset by all four strata makes the two cohort
    rates sum to the overall rate, which is arithmetic, not a result.
    """
    pop = pop or POP
    num=collections.Counter(); den=collections.Counter()
    for u in subset:
        s=strat.get(u)
        if not s or s not in pop: continue
        v=fn(u)
        if v is None: continue
        den[s]+=1; num[s]+=1 if v else 0
    if not den: return None,0,0
    tot=sum(pop.values())
    w=sum(pop[s]*(num[s]/den[s]) for s in pop if den[s])/tot*100
    return w,sum(num.values()),sum(den.values())

def boot_ci(subset, fn, B=4000, seed=11, pop=None):
    """Cluster bootstrap over papers."""
    rnd=random.Random(seed)
    clusters=collections.defaultdict(list)
    for u in subset: clusters[paper[u]].append(u)
    keys=list(clusters)
    if len(keys)<2: return (float('nan'),float('nan'))
    est=[]
    for _ in range(B):
        samp=[]
        for _ in keys: samp += clusters[rnd.choice(keys)]
        w,_,_=wrate(samp,fn,pop)
        if w is not None: est.append(w)
    if not est: return (float('nan'),float('nan'))
    est.sort()
    return (est[int(0.025*len(est))], est[int(0.975*len(est))])

def line(label, subset, fn, pop=None):
    w,num,den=wrate(subset,fn,pop)
    if w is None or den==0:
        print('  %-40s  n=%-4d  (no adjudicable records)' % (label,len(subset))); return
    lo,hi=boot_ci(subset,fn,pop=pop)
    print('  %-40s  raw %3d/%-3d (%5.1f%%)   WEIGHTED %5.1f%%  [%4.1f, %4.1f]'
          % (label,num,den,100*num/den,w,lo,hi))

FRESH_POP={k:v for k,v in POP.items() if k.startswith('fresh')}
MATCHED_POP={k:v for k,v in POP.items() if k.startswith('matched')}

uids=sorted(by)
fresh=[u for u in uids if strat.get(u,'').startswith('fresh')]
matched=[u for u in uids if strat.get(u,'').startswith('matched')]
kept=[u for u in uids if u not in removed]

print('JOINT USABILITY -- all axes passed simultaneously')
print('  (identity both endpoints + applicability + faithfulness + attribution')
print('   + structural consistency + no numeric defect; CI = cluster bootstrap over papers)\n')

print('BEFORE automated quarantine')
line('all audited', uids, usable)
line('  fresh cohort', fresh, usable, FRESH_POP)
line('  matched cohort', matched, usable, MATCHED_POP)

print('\nAFTER automated quarantine (retained records only)')
line('all retained', kept, usable)
line('  fresh retained', [u for u in fresh if u not in removed], usable, FRESH_POP)
line('  matched retained', [u for u in matched if u not in removed], usable, MATCHED_POP)

print('\nSENSITIVITY -- retrospective counted as a faithfulness FAILURE')
line('all audited', uids, lambda u: usable(u,True))
line('all retained', kept, lambda u: usable(u,True))

print('\nCOVERAGE -- records adjudicable on every required axis')
adj=sum(1 for u in uids if usable(u) is not None)
print('  %d of %d (%.1f%%); the rest lacked a verdict on at least one axis' % (adj,len(uids),100*adj/len(uids)))

print('\nLEAKAGE, reported alongside and NEVER folded into usability')
lk=collections.Counter()
for u in uids:
    vals=[sc(r.get('leakage')) for r in by[u]]; vals=[v for v in vals if v]
    lk[vals[0] if vals else 'unparsed']+=1
w,num,den=wrate(uids, lambda u: (lambda v:[x for x in v if x][0] if [x for x in v if x] else None)
                 ([sc(r.get('leakage')) for r in by[u]])=='product_revealing')
print('  raw: %s' % dict(lk))
print('  product_revealing WEIGHTED %.1f%% (raw %d/%d)' % (w,num,den))

print('\nJOINT USABLE AND NOT PRODUCT-REVEALING')
def usable_open(u):
    v=usable(u)
    if v is None: return None
    if not v: return False
    vals=[sc(r.get('leakage')) for r in by[u]]; vals=[x for x in vals if x]
    return bool(vals) and vals[0]!='product_revealing'
line('all audited', uids, usable_open)
line('all retained', kept, usable_open)
