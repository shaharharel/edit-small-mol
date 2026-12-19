#!/usr/bin/env python3
"""Build ONE consolidated audit table, then compute every metric FROM that table.

Every number the team reports must be reproducible from the CSV this writes, by hand
if need be. Columns carry the verdicts, the sampling stratum, the inclusion
probability, the design weight, the automated quarantine prediction and the
adjudication outcome, one row per unique pair; a second file holds all 240 individual
readings before consolidation.

Consolidation rule across multiple readers of one pair: take the WORST verdict on each
axis (a defect reported by any reader is a defect). Reader disagreement is preserved in
the readings file and reported separately as agreement, never averaged away.
"""
import collections, csv, glob, json, os, sys

AUDIT='data/v9_3_audit200'
POP={'fresh__predicted_faulty':68,'fresh__predicted_clean':1326,
     'matched__predicted_faulty':79,'matched__predicted_clean':1548}
# worst-first orderings
ORD={
 'applicability':['insufficient_evidence','different_modification','series_context_only','implements_or_tests'],
 'faithfulness':['unsupported','overstated','retrospective','unverifiable','supported'],
 'attribution':['incorrect','wrong','false','ambiguous','correct'],
 'identity_parent':['contradicted','source_conflict','unverifiable','verified'],
 'identity_product':['contradicted','source_conflict','unverifiable','verified'],
 'structural_consistency':['wrong_change','no_change','extra_change','unresolvable',
                           'consistent_under_alternative','consistent'],
 'leakage':['product_revealing','informative_open','too_vague','not_applicable'],
}
DEFECT={
 'applicability':{'different_modification','insufficient_evidence'},
 'faithfulness':{'overstated','unsupported'},
 'attribution':{'incorrect','wrong','false','ambiguous'},
 'identity_parent':{'contradicted','source_conflict'},
 'identity_product':{'contradicted','source_conflict'},
 'structural_consistency':{'extra_change','no_change','wrong_change','unresolvable'},
}

def sc(v):
    if isinstance(v,bool): return str(v).lower()
    if isinstance(v,(int,float)): return str(v)
    if isinstance(v,str): return v.strip().lower() or None
    if isinstance(v,dict):
        for k in ('verdict','value','class','label','result','overall'):
            if isinstance(v.get(k),str): return v[k].strip().lower()
        return None
    if isinstance(v,list) and v: return sc(v[0])
    return None

def numeric_fields(r):
    """Return (values, units, direction) each in {ok, bad, unknown} -- nested or flat."""
    nc=r.get('numeric_check')
    out={'values':'unknown','units':'unknown','direction':'unknown'}
    if isinstance(nc,dict):
        for k,v in nc.items():
            kl=k.lower(); s=sc(v)
            tgt=('values' if 'value' in kl else 'units' if 'unit' in kl
                 else 'direction' if 'direction' in kl else None)
            if not tgt: continue
            if s in ('true','correct','ok'): out[tgt]='ok'
            elif s in ('false','incorrect','wrong'): out[tgt]='bad'
            elif s in ('unverifiable','unknown','none',None): out[tgt]='unknown'
    elif nc is not None:
        s=sc(nc)
        v='ok' if s in ('true','correct','ok') else 'bad' if s in ('false','incorrect','wrong') else 'unknown'
        out={'values':v,'units':v,'direction':v}
    return out

def main():
    readings=[]
    for f in sorted(glob.glob(os.path.join(AUDIT,'auditors/*/out/verdicts.json'))):
        aud=f.split('/')[-3]; d=json.load(open(f))
        if isinstance(d,dict):
            for k in ('verdicts','records','results'):
                if isinstance(d.get(k),list): d=d[k];break
        for r in d:
            if isinstance(r,dict) and r.get('pair_uid'): readings.append((aud,r))
    print('readings loaded: %d from %d auditors' % (readings,0) if False else
          'readings loaded: %d from %d auditors' % (len(readings),len({a for a,_ in readings})))

    strat={}
    for r in csv.DictReader(open(os.path.join(AUDIT,'SAMPLE_INDEX_DO_NOT_SHIP.csv'))):
        strat[r['pair_uid']]=r['stratum']
    n_samp=collections.Counter(strat.get(u) for u,_ in
                               [(r['pair_uid'],1) for _,r in readings])
    # sample sizes must be counted over UNIQUE pairs, not readings
    uniq=sorted({r['pair_uid'] for _,r in readings})
    n_samp=collections.Counter(strat.get(u) for u in uniq)

    pred=json.load(open('data/v9_3_run/QUARANTINE_PREDICTIONS.run.frozen.json'))
    REM=set(pred['removing_scopes'])
    P={p['pair_uid']:p for p in pred['predictions']}

    # ---- readings file (pre-consolidation, for reader agreement)
    rk=os.path.join(AUDIT,'AUDIT_READINGS_240.csv')
    cols=['auditor','pair_uid','paper_id','episode_id','stratum']+list(ORD)+ \
         ['numeric_values','numeric_units','numeric_direction','note']
    with open(rk,'w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=cols,extrasaction='ignore'); w.writeheader()
        for aud,r in readings:
            u=r['pair_uid']; nf=numeric_fields(r)
            w.writerow(dict(auditor=aud,pair_uid=u,paper_id=u.split('/')[0],
                episode_id=u.rsplit('/',1)[0],stratum=strat.get(u,''),
                numeric_values=nf['values'],numeric_units=nf['units'],
                numeric_direction=nf['direction'],
                note=(r.get('note') or '').replace('\n',' ')[:1500],
                **{ax:(sc(r.get(ax)) or '') for ax in ORD}))
    print('wrote %s (%d rows)' % (rk,len(readings)))

    # ---- consolidated, one row per unique pair
    byu=collections.defaultdict(list)
    for aud,r in readings: byu[r['pair_uid']].append((aud,r))
    def worst(u,ax):
        vals=[sc(r.get(ax)) for _,r in byu[u]]; vals=[v for v in vals if v]
        if not vals: return ''
        for cand in ORD[ax]:
            if cand in vals: return cand
        return vals[0]
    def worst_num(u,key):
        vs=[numeric_fields(r)[key] for _,r in byu[u]]
        return 'bad' if 'bad' in vs else ('ok' if 'ok' in vs else 'unknown')

    ck=os.path.join(AUDIT,'AUDIT_CONSOLIDATED_200.csv')
    ccols=['pair_uid','paper_id','episode_id','stratum','n_readers','readers',
           'N_stratum_population','n_stratum_sampled','inclusion_probability','design_weight',
           'quarantine_scope','quarantine_removing','quarantine_reasons',
           'adjudicated_identity_fault','adjudication_action']+list(ORD)+ \
          ['numeric_values','numeric_units','numeric_direction',
           'identity_pair_verified','joint_axes_adjudicable','joint_usable',
           'joint_usable_strict_retro','exclusion_reason']
    rows=[]
    for u in uniq:
        s=strat.get(u,'')
        Np=POP.get(s,0); ns=n_samp.get(s,0)
        incl = ns/Np if Np else 0
        wgt  = Np/ns if ns else 0
        pr=P.get(u)
        scope=pr['scope'] if pr else ''
        removing = bool(pr and pr['scope'] in REM)
        d={ax:worst(u,ax) for ax in ORD}
        nf={k:worst_num(u,k) for k in ('values','units','direction')}
        ipar,iprod=d['identity_parent'],d['identity_product']
        ident_fault = (ipar in ('contradicted','source_conflict')) or \
                      (iprod in ('contradicted','source_conflict'))
        pair_ver = ('verified' if (ipar=='verified' and iprod=='verified')
                    else ('unadjudicable' if not ipar or not iprod else 'not_verified'))
        # joint scoring: every required axis must carry a verdict
        missing=[ax for ax in DEFECT if not d[ax]]
        adjudicable = not missing
        usable=strict=''
        if adjudicable:
            bad=any(d[ax] in DEFECT[ax] for ax in DEFECT) \
                or ipar=='unverifiable' or iprod=='unverifiable' \
                or 'bad' in nf.values()
            usable = 'no' if bad else 'yes'
            strict = 'no' if (bad or d['faithfulness']=='retrospective') else 'yes'
        rows.append(dict(pair_uid=u,paper_id=u.split('/')[0],episode_id=u.rsplit('/',1)[0],
            stratum=s,n_readers=len(byu[u]),readers='|'.join(a for a,_ in byu[u]),
            N_stratum_population=Np,n_stratum_sampled=ns,
            inclusion_probability=round(incl,6),design_weight=round(wgt,4),
            quarantine_scope=scope,quarantine_removing='yes' if removing else 'no',
            quarantine_reasons='|'.join(pr['reasons']) if pr else '',
            adjudicated_identity_fault='yes' if ident_fault else 'no',
            adjudication_action=('removed_by_automation' if removing else
                                 ('removed_on_adjudication' if ident_fault else 'retained')),
            identity_pair_verified=pair_ver,
            joint_axes_adjudicable='yes' if adjudicable else 'no',
            joint_usable=usable, joint_usable_strict_retro=strict,
            exclusion_reason=('' if adjudicable else 'no_verdict:'+','.join(sorted(missing))),
            numeric_values=nf['values'],numeric_units=nf['units'],numeric_direction=nf['direction'],
            **d))
    with open(ck,'w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=ccols,extrasaction='ignore'); w.writeheader()
        for r in rows: w.writerow(r)
    print('wrote %s (%d rows)' % (ck,len(rows)))
    json.dump({'population':POP,'sampled':dict(n_samp),
               'weights':{s:POP[s]/n_samp[s] for s in POP if n_samp.get(s)},
               'n_readings':len(readings),'n_unique_pairs':len(uniq)},
              open(os.path.join(AUDIT,'SAMPLING_DESIGN.json'),'w'),indent=1)
    print('wrote %s/SAMPLING_DESIGN.json' % AUDIT)

if __name__=='__main__':
    main()
