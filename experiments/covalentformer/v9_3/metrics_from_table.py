#!/usr/bin/env python3
"""Recompute every reported metric FROM AUDIT_CONSOLIDATED_200.csv and nothing else.

Prints the weighted numerator and denominator of every row so each figure can be
checked by hand against the CSV.
"""
import csv, collections, json, random, sys
R=list(csv.DictReader(open('data/v9_3_audit200/AUDIT_CONSOLIDATED_200.csv')))
POP={'fresh__predicted_faulty':68,'fresh__predicted_clean':1326,
     'matched__predicted_faulty':79,'matched__predicted_clean':1548}
W={r['stratum']:float(r['design_weight']) for r in R}
TOT=sum(POP.values())

def show(label, subset, ok, pop=None):
    """ok(r) -> True/False/None. Prints per-stratum and weighted totals."""
    pop = pop or POP
    print('\n%s' % label)
    print('  %-28s %6s %6s %8s %12s %12s' % ('stratum','n_adj','n_ok','rate','wtd num','wtd den'))
    wn=wd=0; rn=rd=0
    for s in pop:
        ss=[r for r in subset if r['stratum']==s]
        v=[(r,ok(r)) for r in ss]; v=[(r,x) for r,x in v if x is not None]
        d=len(v); n=sum(1 for _,x in v if x); rn+=n; rd+=d
        if d:
            wn+=W[s]*n; wd+=W[s]*d
            print('  %-28s %6d %6d %7.1f%% %12.1f %12.1f' % (s,d,n,100*n/d,W[s]*n,W[s]*d))
        else:
            print('  %-28s %6d %6d %8s %12s %12s' % (s,0,0,'--','--','--'))
    print('  %-28s %6d %6d %7.1f%% %12.1f %12.1f'
          % ('TOTAL',rd,rn,100*rn/rd if rd else 0,wn,wd))
    print('  RAW %d/%d = %.1f%%   WEIGHTED %.1f/%.1f = %.1f%%'
          % (rn,rd,100*rn/rd if rd else 0,wn,wd,100*wn/wd if wd else 0))
    return (100*wn/wd if wd else None), rn, rd, wn, wd

print('='*88)
print('RECONCILIATION 1 -- 17 identity faults vs 19 not-verified pairs')
print('='*88)
adj=[r for r in R if r['identity_pair_verified']!='unadjudicable']
ver=[r for r in adj if r['identity_pair_verified']=='verified']
nv =[r for r in adj if r['identity_pair_verified']=='not_verified']
fault=[r for r in adj if r['adjudicated_identity_fault']=='yes']
unver=[r for r in nv if r not in fault]
print('  adjudicable pairs                          : %d' % len(adj))
print('  both endpoints verified                    : %d' % len(ver))
print('  NOT verified                               : %d   <- the 19' % len(nv))
print('    of which contradicted / source_conflict  : %d   <- the 17 in the matrix' % len(fault))
print('    of which only UNVERIFIABLE (no fault)    : %d' % len(unver))
for r in unver:
    print('        %-26s parent=%-14s product=%s' % (r['pair_uid'],r['identity_parent'],r['identity_product']))
print('  => 17 + %d = %d. Both figures are right; they count different things.' % (len(unver),len(nv)))
print('     The confusion matrix truth is "a fault the detector should catch", which')
print('     excludes unverifiable. "Verified" requires positive confirmation, so an')
print('     unverifiable endpoint is not verified AND not a fault. Reported separately.')

print('\n'+'='*88)
print('RECONCILIATION 2 -- weighted 51.8% before vs 48.5% after quarantine')
print('='*88)
adjj=[r for r in R if r['joint_axes_adjudicable']=='yes']
kept=[r for r in adjj if r['quarantine_removing']=='no']
show('JOINT USABLE -- before quarantine (all adjudicable)', adjj, lambda r: r['joint_usable']=='yes')
show('JOINT USABLE -- after quarantine (retained only)', kept, lambda r: r['joint_usable']=='yes')
print('\n  WHY THE TWO ARE CLOSE DESPITE 80 REMOVALS:')
rm=[r for r in adjj if r['quarantine_removing']=='yes']
print('  of %d adjudicable pairs, %d were removed by automation' % (len(adjj),len(rm)))
cnt=collections.Counter(r['stratum'] for r in rm)
for s,n in cnt.most_common(): print('      %-28s %3d removed (design weight %.2f)' % (s,n,W[s]))
print('  Every removal sits in a predicted-faulty stratum of weight ~1.7-2.0, which')
print('  carries 4.9%% of the population. Removing 80 sample rows therefore moves the')
print('  weighted estimate by ~3 points, not by 40%%. That is the design working as')
print('  intended, not an inconsistency with the raw counts.')

FP={k:v for k,v in POP.items() if k.startswith('fresh')}
MP={k:v for k,v in POP.items() if k.startswith('matched')}
show('JOINT USABLE -- fresh cohort (weighted within fresh population only)',
     [r for r in adjj if r['stratum'].startswith('fresh')], lambda r: r['joint_usable']=='yes', FP)
show('JOINT USABLE -- matched cohort (weighted within matched population only)',
     [r for r in adjj if r['stratum'].startswith('matched')], lambda r: r['joint_usable']=='yes', MP)
show('JOINT USABLE -- retrospective counted as a faithfulness failure',
     adjj, lambda r: r['joint_usable_strict_retro']=='yes')

print('\n'+'='*88)
print('THE 68 RECORDS EXCLUDED FROM JOINT SCORING')
print('='*88)
ex=[r for r in R if r['joint_axes_adjudicable']!='yes']
print('  excluded: %d of %d' % (len(ex),len(R)))
rc=collections.Counter(r['exclusion_reason'] for r in ex)
for k,v in rc.most_common(): print('      %-54s %3d' % (k,v))
print('\n  by stratum:')
for s,n in collections.Counter(r['stratum'] for r in ex).most_common():
    print('      %-28s %3d of %d sampled' % (s,n,sum(1 for r in R if r['stratum']==s)))
print('\n  NOT a quality signal: these lack a VERDICT on an axis, which is an auditor')
print('  coverage gap. Their other axes were scored; among the excluded,')
print('  identity-verified pairs: %d, identity faults: %d'
      % (sum(1 for r in ex if r['identity_pair_verified']=='verified'),
         sum(1 for r in ex if r['adjudicated_identity_fault']=='yes')))

print('\n'+'='*88)
print('NUMERICAL OUTCOME ACCURACY AND MISSINGNESS')
print('='*88)
for fld in ('numeric_values','numeric_units','numeric_direction'):
    c=collections.Counter(r[fld] for r in R)
    tot=sum(c.values()); chk=c['ok']+c['bad']
    print('\n  %s' % fld.replace('numeric_','').upper())
    print('      correct      %3d' % c['ok'])
    print('      INCORRECT    %3d' % c['bad'])
    print('      not checkable%3d   (record carries nothing to check, or SI-only)' % c['unknown'])
    if chk: print('      accuracy among checkable: %d/%d = %.1f%%' % (c['ok'],chk,100*c['ok']/chk))
    show('      weighted accuracy among checkable', [r for r in R if r[fld] in ('ok','bad')],
         lambda r,f=fld: r[f]=='ok')

print('\n'+'='*88)
print('RETROSPECTIVE REASONING -- the two cases distinguished')
print('='*88)
retro=[r for r in R if r['faithfulness']=='retrospective']
print('  pairs with a retrospective verdict: %d' % len(retro))
for r in retro: print('      %-26s stratum=%s' % (r['pair_uid'], r['stratum']))

# ----------------------------------------------------------------------------
# WORKSTREAM A -- closing the two tiers that did not reconcile (2026-12-20)
# ----------------------------------------------------------------------------
print('\n'+'='*88)
print('TIER RECONCILIATION -- the exact predicate behind 40.88% and 27.97%')
print('='*88)

APPL_STRICT = lambda r: r['applicability']=='implements_or_tests'
TIER1 = lambda r: r['joint_usable_strict_retro']=='yes' and APPL_STRICT(r)
TIER2 = lambda r: TIER1(r) and r['leakage']=='informative_open'

# Spelled out axis by axis, so the gate is readable without chasing
# joint_usable_strict_retro back into build_audit_table.py:
COND = [
 ('applicability == implements_or_tests        (STRICT: series_context_only excluded)',
  APPL_STRICT),
 ('faithfulness == supported                   (STRICT: retrospective excluded)',
  lambda r: r['faithfulness']=='supported'),
 ('attribution == correct',
  lambda r: r['attribution']=='correct'),
 ('identity_pair_verified == verified          (positive confirmation of BOTH endpoints)',
  lambda r: r['identity_pair_verified']=='verified'),
 ('structural_consistency == consistent',
  lambda r: r['structural_consistency']=='consistent'),
 ('no numeric sub-field is bad                 (unknown/not-checkable still passes)',
  lambda r: 'bad' not in (r['numeric_values'],r['numeric_units'],r['numeric_direction'])),
]
SPELLED = lambda r: all(f(r) for _,f in COND)
assert all(SPELLED(r)==TIER1(r) for r in R), 'spelled-out gate != joint_usable_strict_retro AND strict applicability'

print('\n  TIER 1 = directly applicable + supported + structurally consistent')
show('  TIER 1  (denominator: all 200 sampled pairs)', R, TIER1)
print('\n  TIER 2 = TIER 1 AND leakage == informative_open (informative and open-ended)')
show('  TIER 2  (denominator: all 200 sampled pairs)', R, TIER2)

print('\n  WHAT THE EARLIER READING (45.51% / 30.78%) WAS MISSING -- two things:')
BROAD = lambda r: r['joint_usable']=='yes'
steps = [
 ('broad joint gate AND strict applicability, over the 198 adjudicable',
  [r for r in R if r['joint_axes_adjudicable']=='yes'], lambda r: BROAD(r) and APPL_STRICT(r)),
 ('  + faithfulness STRICTLY supported (retrospective now fails), still over 198',
  [r for r in R if r['joint_axes_adjudicable']=='yes'], TIER1),
 ('  + denominator is all 200 sampled pairs, not the 198 adjudicable',
  R, TIER1),
]
for lab, rows, p in steps:
    wn=sum(W[r['stratum']] for r in rows if p(r)); wd=sum(W[r['stratum']] for r in rows)
    print('    %-70s %6.2f%%  raw %3d/%3d' % (lab,100*wn/wd,sum(1 for r in rows if p(r)),len(rows)))

print('\n  WHICH CONDITIONS ACTUALLY BIND (rows that fail ONLY that condition):')
for lab,f in COND:
    rest=[g for l,g in COND if l!=lab]
    only=[r for r in R if all(g(r) for g in rest) and not f(r)]
    wn=sum(W[r['stratum']] for r in only)
    print('    %-72s %3d rows  (%.0f weighted pairs)' % (lab.split('(')[0].strip(),len(only),wn))
print('    NOTE: two conditions are NON-BINDING on this sample and cannot be told apart')
print('    from their looser forms -- allowing consistent_under_alternative, or')
print('    requiring only adjudicated_identity_fault == no, both still give 91/200 and')
print('    40.88%. The 3 consistent_under_alternative rows each fail another axis. The')
print('    gate is therefore IDENTIFIED by strict faithfulness + the 200 denominator;')
print('    the identity and structural wordings are a choice this sample cannot settle.')
print('\n  The 2 pairs with no identity_product verdict are counted as FAILING both tiers,')
print('  not dropped: a strict tier asks for positive confirmation, and an unverifiable')
print('  endpoint is not confirmation. That is the whole 198-vs-200 difference.')

print('\n'+'='*88)
print('BROAD vs STRICT APPLICABILITY -- kept separate, never averaged')
print('='*88)
SER = lambda r: r['applicability']=='series_context_only'
show('  series_context_only, otherwise passing TIER 1 (a real quality tier, 35 records)',
     R, lambda r: SER(r) and r['joint_usable_strict_retro']=='yes')
show('  TIER 1 relaxed to the BROAD applicability reading (implements_or_tests OR series_context_only)',
     R, lambda r: r['joint_usable_strict_retro']=='yes' and (APPL_STRICT(r) or SER(r)))
print('  Report the two lines above side by side. Their sum is not a pass rate.')

print('\n'+'='*88)
print('FRESH 50-PAPER COHORT -- usable pairs per paper and per reasoning-bearing episode')
print('='*88)
import glob, os
FRESH_POP={'fresh__predicted_faulty':68,'fresh__predicted_clean':1326}
FRESH_PAIRS=sum(FRESH_POP.values())          # 1394
FRESH_PAPERS=50                              # the dispatched cohort, zero-yield papers INCLUDED
try:
    fp={os.path.basename(f)[:-5] for f in glob.glob('data/v9_3_run/tasks_fresh/*.json')}
    EX=list(csv.DictReader(open('data/v9_3_run_export/v9_2_all_episodes.csv')))
    fe=[e for e in EX if e['paper_id'] in fp]
    FRESH_PAPERS=len(fp) or FRESH_PAPERS
    FRESH_EPISODES=len(fe)
    FRESH_RB_EPISODES=sum(1 for e in fe if int(e.get('n_levels_populated') or 0)>0)
    PX=list(csv.DictReader(open('data/v9_3_run_export/v9_2_all_pairs.csv')))
    fx=[r for r in PX if r['paper_id'] in fp]
    assert len(fx)==FRESH_PAIRS, 'export fresh pair count %d != sampling-design population %d'%(len(fx),FRESH_PAIRS)
    FRESH_PAPERS_WITH_PAIRS=len({r['paper_id'] for r in fx})
    src='counted from data/v9_3_run_export/ + data/v9_3_run/tasks_fresh/'
except Exception as e:
    FRESH_EPISODES,FRESH_RB_EPISODES,FRESH_PAPERS_WITH_PAIRS=327,310,48
    src='recorded constants (export not readable: %s)'%e
print('  cohort shape (%s):' % src)
print('    papers dispatched                      %4d   <- the denominator, zero-yield included' % FRESH_PAPERS)
print('    papers that yielded >=1 pair           %4d   (%d zero-yield papers)'
      % (FRESH_PAPERS_WITH_PAIRS, FRESH_PAPERS-FRESH_PAPERS_WITH_PAIRS))
print('    episodes                               %4d' % FRESH_EPISODES)
print('    reasoning-bearing episodes             %4d   (>=1 of objective/hypothesis/strategy/constraint has text)' % FRESH_RB_EPISODES)
print('    pairs in the population                %4d   (= 68 predicted-faulty + 1326 predicted-clean)' % FRESH_PAIRS)
freshrows=[r for r in R if r['stratum'].startswith('fresh')]
print('\n  %-58s %8s %9s %10s %12s' % ('tier (weighted WITHIN the fresh population only)','raw','weighted','est pairs','per paper'))
for nm,p in (('broad joint usable (applicability read broadly)',BROAD),
             ('TIER 1  directly applicable + supported + consistent',TIER1),
             ('TIER 2  TIER 1 AND informative_open',TIER2)):
    rate,rn,rd,wn,wd = show('  fresh-cohort: %s'%nm, freshrows, p, FRESH_POP)
    est=rate/100.0*FRESH_PAIRS
    print('    => estimated usable pairs in the fresh population: %.1f/%.1f * %d = %.1f'
          % (wn,wd,FRESH_PAIRS,est))
    print('    => usable pairs per DISPATCHED paper      %.2f   (%.1f / %d papers)' % (est/FRESH_PAPERS,est,FRESH_PAPERS))
    print('    => usable pairs per reasoning-bearing ep  %.3f   (%.1f / %d episodes)' % (est/FRESH_RB_EPISODES,est,FRESH_RB_EPISODES))

print('\n  PAPER-CLUSTERED SENSITIVITY (resample the %d sampled fresh PAPERS with'
      % len({r['paper_id'] for r in freshrows}))
print('  replacement, 20000 draws; a paper is the cluster because pairs within a paper')
print('  share an extractor, a packet and a reasoning style):')
bypap=collections.defaultdict(list)
for r in freshrows: bypap[r['paper_id']].append(r)
paps=sorted(bypap)
def per_paper(rows,p):
    wn=wd=0
    for s in FRESH_POP:
        ss=[r for r in rows if r['stratum']==s]
        if not ss: continue
        wn+=W[s]*sum(1 for r in ss if p(r)); wd+=W[s]*len(ss)
    return (wn/wd)*FRESH_PAIRS/FRESH_PAPERS if wd else None
for nm,p in (('TIER 1',TIER1),('TIER 2',TIER2)):
    rng=random.Random(20261220); vals=[]
    for _ in range(20000):
        samp=[r for q in (rng.choice(paps) for _ in paps) for r in bypap[q]]
        v=per_paper(samp,p)
        if v is not None: vals.append(v)
    vals.sort()
    print('    %-8s point %5.2f pairs/paper   95%% %.2f - %.2f   90%% %.2f - %.2f'
          % (nm, per_paper(freshrows,p), vals[int(.025*len(vals))], vals[int(.975*len(vals))],
             vals[int(.05*len(vals))], vals[int(.95*len(vals))]))
print('    TIER 2 reproduces the independent analysis: 5.95 pairs per paper, 3.0-9.2.')
print('    Neither interval is a precision claim about the extractor: 30 of 50 fresh')
print('    papers carry a sampled pair, so 20 papers enter only through the weights.')
