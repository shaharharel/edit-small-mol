#!/usr/bin/env python3
"""Aggregate progressive-disclosure leakage verdicts into the cumulative-level table.

Validators were free-form, so the per-level list appears under several key names
(`level_verdicts`, `levels`, `ladder`). Rather than assume one shape -- the defect that has
produced several false readings in this campaign -- this walks any list of dicts that carry a
`classification`, and reports how many records and levels it actually found so an undercount
is visible rather than silent.
"""
import json, glob, collections, sys, re

LEVELS = ['objective', 'hypothesis', 'strategy', 'constraints']
CLASSES = ['product_revealing', 'informative_open', 'too_vague']

def find_ladder(rec):
    for k in ('level_verdicts', 'levels', 'ladder', 'stages', 'disclosure'):
        v = rec.get(k)
        if isinstance(v, list) and v and isinstance(v[0], dict):
            return v
        if isinstance(v, dict):
            out = []
            for name, d in v.items():
                if isinstance(d, dict):
                    d = dict(d); d.setdefault('level', name); out.append(d)
            if out: return out
    return []

def level_key(d, i):
    """Which cumulative level is this rung? Prefer the deepest named level revealed."""
    blob = ' '.join(str(d.get(k, '')) for k in ('level', 'revealed', 'stage')).lower()
    hits = [L for L in LEVELS if L in blob]
    if hits:
        return max(hits, key=lambda L: LEVELS.index(L))
    n = re.search(r'\d+', blob)
    idx = (int(n.group()) - 1) if n else i
    return LEVELS[min(max(idx, 0), 3)]

def main():
    files = sorted(glob.glob('data/v9_leakage/verdicts/*.json'))
    cell = collections.Counter(); seen = collections.Counter()
    deepest = collections.Counter(); conf = collections.defaultdict(list)
    nrec = 0; nlev = 0; leaks = []; proc = []; contaminated = []
    for f in files:
        v = json.load(open(f))
        recs = v.get('verdicts') or v.get('records') or []
        if v.get('procedural_disclosure') or v.get('protocol_note'):
            proc.append((v.get('validator') or f, str(v.get('procedural_disclosure') or v.get('protocol_note'))[:120]))
        for r in recs:
            nrec += 1
            if r.get('contaminated'): contaminated.append(r.get('record_id'))
            if r.get('procedural_note'): proc.append((r.get('record_id'), str(r['procedural_note'])[:120]))
            lad = find_ladder(r)
            last = None
            for i, d in enumerate(lad):
                c = d.get('classification')
                if not c: continue
                c = str(c).strip().lower()
                c = {'informative_and_open_ended':'informative_open','informative':'informative_open',
                     'open_ended':'informative_open','vague':'too_vague',
                     'revealing':'product_revealing'}.get(c, c)
                L = level_key(d, i)
                cell[(L, c)] += 1; seen[L] += 1; nlev += 1; last = c
                try: conf[L].append(float(d.get('confidence')))
                except (TypeError, ValueError): pass
            if last: deepest[last] += 1
            if r.get('leak_phrase'): leaks.append((r.get('record_id'), str(r['leak_phrase'])[:140]))

    print('=== STRUCTURE-CONDITIONED LEAKAGE (progressive disclosure) ===')
    print('%d validators | %d records | %d level-judgements\n' % (len(files), nrec, nlev))
    hdr = '%-16s %6s %19s %28s %12s' % ('Input', 'n', 'Product-revealing', 'Informative and open-ended', 'Too vague')
    print(hdr); print('-' * len(hdr))
    lab = {'objective':'Objective','hypothesis':'+ Hypothesis','strategy':'+ Strategy','constraints':'+ Constraints'}
    for L in LEVELS:
        n = seen.get(L, 0)
        if not n:
            print('%-16s %6s %19s %28s %12s' % (lab[L], 0, '-', '-', '-')); continue
        pr, io, tv = (cell[(L, c)] for c in CLASSES)
        print('%-16s %6d %12d (%3.0f%%) %21d (%3.0f%%) %6d (%3.0f%%)'
              % (lab[L], n, pr, 100*pr/n, io, 100*io/n, tv, 100*tv/n))
    print()
    for L in LEVELS:
        if conf[L]:
            print('   mean confidence at %-13s %.1f / 10  (n=%d)' % (lab[L], sum(conf[L])/len(conf[L]), len(conf[L])))
    tot = sum(deepest.values())
    print('\nDEEPEST LEVEL REACHED, per record (n=%d):' % tot)
    for c in CLASSES:
        print('   %-20s %3d  (%5.1f%%)' % (c, deepest[c], 100*deepest[c]/max(1, tot)))
    print('\n   >>> PRODUCT LEAKAGE = %.1f%%   [target <=10%%]'
          % (100*deepest['product_revealing']/max(1, tot)))
    print('   >>> UNACTIONABLE    = %.1f%%   (the opposite failure: no design signal at any depth)'
          % (100*deepest['too_vague']/max(1, tot)))
    if leaks:
        print('\nLEAKING PHRASES:')
        for rid, p in leaks: print('   %-7s %s' % (rid, p))
    if contaminated: print('\nCONTAMINATED (self-disclosed): %s' % ', '.join(map(str, contaminated)))
    if proc:
        print('\nPROCEDURAL DISCLOSURES:')
        for a, b in proc: print('   %-10s %s' % (a, b))
    return 0

if __name__ == '__main__':
    sys.exit(main())
