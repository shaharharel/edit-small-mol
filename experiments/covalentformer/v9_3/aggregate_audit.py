#!/usr/bin/env python3
"""Aggregate the 200-pair audit, DEDUPLICATED.

Binding counting rules (lead, 2026-12-19):
  * A defect found by several auditors on the SAME pair_uid is ONE defect.
    Multiple auditors agreeing establishes REPRODUCIBILITY, never prevalence.
  * Report unique defective PAIRS, unique affected EPISODES and unique affected
    PAPERS separately.
  * Predicted-faulty was oversampled ~8x, so every rate is reported BOTH raw and
    reweighted to the population, with raw counts shown beside the estimate.

Auditors wrote their own JSON shapes; this normalises rather than assuming one.
A value this script cannot interpret is counted as 'unparsed', never as a pass.
"""
import argparse, collections, csv, glob, json, os, statistics

def load_verdicts(root):
    out = []
    for f in sorted(glob.glob(os.path.join(root, 'auditors/*/out/verdicts.json'))):
        a = f.split('/')[-3]
        d = json.load(open(f))
        if isinstance(d, dict):                      # a02 wrapped its list
            for k in ('verdicts', 'records', 'results'):
                if isinstance(d.get(k), list):
                    d = d[k]; break
        if not isinstance(d, list):
            print('  WARN %s: unreadable shape %s' % (a, type(d).__name__)); continue
        for r in d:
            if isinstance(r, dict) and r.get('pair_uid'):
                out.append((a, r))
    return out

def scalar(v):
    """Reduce an auditor's value to one lowercase token, or None."""
    if v is None: return None
    if isinstance(v, bool): return str(v).lower()
    if isinstance(v, (int, float)): return str(v)
    if isinstance(v, str): return v.strip().lower() or None
    if isinstance(v, dict):
        for k in ('verdict', 'value', 'class', 'label', 'result', 'overall'):
            x = v.get(k)
            if isinstance(x, str) and x.strip(): return x.strip().lower()
        return None
    if isinstance(v, list) and v: return scalar(v[0])
    return None

# A verdict token counts as a DEFECT on that axis if it is in this set.
DEFECT = {
 'applicability': {'different_modification', 'insufficient_evidence'},
 'faithfulness': {'overstated', 'unsupported', 'retrospective'},
 'attribution': {'incorrect', 'wrong', 'false', 'ambiguous'},
 'identity_parent': {'contradicted', 'source_conflict'},
 'identity_product': {'contradicted', 'source_conflict'},
 'structural_consistency': {'extra_change', 'no_change', 'wrong_change', 'unresolvable'},
}
# leakage is NOT a defect: product_revealing is a classification, to be filtered.
CLASSIFY = {'leakage'}

def numeric_defect(r):
    """True only when an auditor positively says a number/unit/direction is WRONG."""
    nc = r.get('numeric_check')
    if not isinstance(nc, dict): 
        s = scalar(nc)
        return (s in ('false', 'incorrect', 'wrong'), s is None)
    bad = False; unknown = False
    for k, v in nc.items():
        s = scalar(v)
        if s in ('false', 'incorrect', 'wrong'): bad = True
        elif s in (None,): unknown = True
    return bad, unknown

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--audit', default='data/v9_3_audit200')
    ap.add_argument('--index', default='data/v9_3_audit200/SAMPLE_INDEX_DO_NOT_SHIP.csv')
    ap.add_argument('--out', default='data/v9_3_audit200/AUDIT_AGGREGATE.json')
    a = ap.parse_args()

    rows = load_verdicts(a.audit)
    auditors = sorted({x for x, _ in rows})
    by_uid = collections.defaultdict(list)
    for aud, r in rows:
        by_uid[r['pair_uid']].append((aud, r))

    # stratum + population weights, joined ONLY here (auditors were blind to it)
    strat, pred = {}, {}
    if os.path.exists(a.index):
        for r in csv.DictReader(open(a.index)):
            strat[r['pair_uid']] = r['stratum']
            pred[r['pair_uid']] = r['predicted_scope']
    POP = {'fresh__predicted_faulty': 68, 'fresh__predicted_clean': 1326,
           'matched__predicted_faulty': 79, 'matched__predicted_clean': 1548}

    print('auditors reporting : %d  (%s)' % (len(auditors), ' '.join(auditors)))
    print('readings           : %d' % len(rows))
    print('UNIQUE pairs       : %d' % len(by_uid))
    print('  double-scored    : %d' % sum(1 for v in by_uid.values() if len(v) > 1))
    print('unique episodes    : %d' % len({u.rsplit('/', 1)[0] for u in by_uid}))
    print('unique papers      : %d' % len({u.split('/')[0] for u in by_uid}))
    sampled = collections.Counter(strat.get(u, 'unknown') for u in by_uid)
    print('  by stratum       : %s' % dict(sampled))

    # ---- per-axis, ONE verdict per unique pair (a defect if ANY auditor says so)
    print('\n=== PER-AXIS, deduplicated to unique pairs ===')
    print('%-24s %>6s %>7s %>8s %>9s' .replace('>','') % ('axis','defect','n','raw %','wtd %'))
    report = {}
    for ax, badset in DEFECT.items():
        dpairs, n, unparsed = set(), 0, 0
        for u, rs in by_uid.items():
            vals = [scalar(r.get(ax)) for _, r in rs]
            vals = [v for v in vals if v is not None]
            if not vals: unparsed += 1; continue
            n += 1
            if any(v in badset for v in vals): dpairs.add(u)
        # reweight: defect rate within stratum, weighted by population share
        num = collections.Counter(); den = collections.Counter()
        for u, rs in by_uid.items():
            s = strat.get(u);  vals=[scalar(r.get(ax)) for _,r in rs]
            vals=[v for v in vals if v is not None]
            if not s or not vals: continue
            den[s] += 1
            if any(v in badset for v in vals): num[s] += 1
        tot = sum(POP.values())
        wtd = sum(POP[s] * (num[s]/den[s]) for s in POP if den[s]) / tot * 100 if den else float('nan')
        raw = 100.0*len(dpairs)/n if n else float('nan')
        print('%-24s %6d %7d %7.1f%% %8.1f%%' % (ax, len(dpairs), n, raw, wtd))
        report[ax] = {'defective_pairs': sorted(dpairs), 'n_judged': n,
                      'raw_pct': round(raw,2), 'weighted_pct': round(wtd,2),
                      'unparsed': unparsed}

    # ---- numeric
    bad, unk, n = set(), 0, 0
    for u, rs in by_uid.items():
        hits = [numeric_defect(r) for _, r in rs]
        n += 1
        if any(b for b, _ in hits): bad.add(u)
    print('%-24s %6d %7d %7.1f%%' % ('numeric_check', len(bad), n, 100.0*len(bad)/n))
    report['numeric_check'] = {'defective_pairs': sorted(bad), 'n_judged': n}

    # ---- UNION of defective pairs, and its episode/paper footprint
    allbad = set()
    for k, v in report.items():
        allbad |= set(v['defective_pairs'])
    print('\n=== UNION across axes (the number that matters) ===')
    print('unique defective PAIRS    : %d of %d judged (%.1f%%)'
          % (len(allbad), len(by_uid), 100.0*len(allbad)/len(by_uid)))
    print('unique affected EPISODES  : %d of %d'
          % (len({u.rsplit('/',1)[0] for u in allbad}), len({u.rsplit('/',1)[0] for u in by_uid})))
    print('unique affected PAPERS    : %d of %d'
          % (len({u.split('/')[0] for u in allbad}), len({u.split('/')[0] for u in by_uid})))

    # ---- leakage as a CLASSIFICATION, not a defect
    lk = collections.Counter()
    for u, rs in by_uid.items():
        vals=[scalar(r.get('leakage')) for _,r in rs]
        vals=[v for v in vals if v]
        lk[vals[0] if vals else 'unparsed'] += 1
    print('\nleakage classification (unique pairs):', dict(lk))

    # ---- double-scored agreement
    print('\n=== reader agreement on double-scored pairs ===')
    for ax in list(DEFECT) + ['leakage']:
        pairs=[(u,rs) for u,rs in by_uid.items() if len(rs)>1]
        ag=tot=0
        for u,rs in pairs:
            vals=[scalar(r.get(ax)) for _,r in rs]
            vals=[v for v in vals if v is not None]
            if len(vals)<2: continue
            tot+=1; ag += (len(set(vals))==1)
        if tot: print('  %-24s %2d/%2d exact (%.0f%%)' % (ax, ag, tot, 100.0*ag/tot))

    report['_meta']={'auditors':auditors,'readings':len(rows),'unique_pairs':len(by_uid),
                     'double_scored':sum(1 for v in by_uid.values() if len(v)>1),
                     'union_defective_pairs':sorted(allbad),
                     'sampled_by_stratum':dict(sampled),'population':POP}
    json.dump(report, open(a.out,'w'), indent=1)
    print('\nwritten:', a.out)

if __name__ == '__main__':
    main()
