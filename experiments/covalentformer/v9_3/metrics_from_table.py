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
