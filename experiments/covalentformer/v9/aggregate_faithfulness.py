#!/usr/bin/env python3
"""Aggregate faithfulness verdicts, scoring each reasoning LEVEL independently.

An unsupported hypothesis does not invalidate a legitimate objective, so levels are counted
separately and records are additionally classified by their worst level. Results are reported
raw and population-weighted: the 36 episodes were drawn from six strata of unequal size, so the
raw mean is not an estimate of the corpus.
"""
import json, glob, collections, sys

GOOD = 'supported'
ORDER = ['supported', 'overstated', 'retrospective', 'unsupported', 'unverifiable']
SEV = {'supported': 0, 'unverifiable': 1, 'overstated': 2, 'retrospective': 3, 'unsupported': 4}

def main():
    s = json.load(open('data/v9_faithfulness/SAMPLE.json'))
    meta = {r['record_id']: r for r in s['records']}
    strata = s.get('strata') or {}
    rows = []
    for f in sorted(glob.glob('data/v9_faithfulness/verdicts/*.json')):
        v = json.load(open(f))
        for r in v.get('records') or v.get('verdicts') or []:
            rid = r.get('record_id'); m = meta.get(rid, {})
            lv = r.get('levels') or {}
            if isinstance(lv, list):
                lv = {d.get('level', i): d for i, d in enumerate(lv)}
            levels = {}
            for name, d in lv.items():
                verd = d.get('verdict') if isinstance(d, dict) else d
                if verd: levels[str(name).lower()] = str(verd).strip().lower()
            rows.append({'rid': rid, 'validator': v.get('validator') or f.split('/')[-1][:-5],
                         'levels': levels, 'meta': m,
                         'attribution_ok': r.get('attribution_ok'),
                         'pair_link_ok': r.get('pair_link_ok')})
    if not rows:
        print('no verdicts yet'); return 0

    lvl = collections.Counter(); bylevel = collections.Counter()
    for r in rows:
        for name, verd in r['levels'].items():
            lvl[verd] += 1; bylevel[(name, verd)] += 1
    tot = sum(lvl.values())
    print('=== SCIENTIFIC FAITHFULNESS ===')
    print('%d validators | %d records | %d populated reasoning levels\n'
          % (len({r['validator'] for r in rows}), len(rows), tot))
    for k in ORDER:
        if lvl[k]: print('   %-16s %3d  (%5.1f%%)' % (k, lvl[k], 100*lvl[k]/tot))
    print('\n   >>> LEVEL FIDELITY = %.1f%% supported   [target >=90%%]' % (100*lvl[GOOD]/tot))

    print('\nBY REASONING LEVEL (each scored independently):')
    print('   %-14s %6s %10s %12s %14s' % ('level', 'n', 'supported', 'overstated', 'retrospective'))
    for name in ('objective', 'hypothesis', 'strategy', 'constraints'):
        n = sum(v for (a, b), v in bylevel.items() if a == name)
        if not n: continue
        print('   %-14s %6d %7d (%3.0f%%) %7d (%3.0f%%) %8d (%3.0f%%)'
              % (name, n, bylevel[(name, GOOD)], 100*bylevel[(name, GOOD)]/n,
                 bylevel[(name, 'overstated')], 100*bylevel[(name, 'overstated')]/n,
                 bylevel[(name, 'retrospective')], 100*bylevel[(name, 'retrospective')]/n))

    def split(label, keyfn):
        d = collections.Counter(); seen = collections.Counter()
        for r in rows:
            k = keyfn(r)
            if k is None: continue
            for verd in r['levels'].values():
                seen[k] += 1; d[(k, verd)] += 1
        if not seen: return
        print('\n%s' % label)
        for k in sorted(seen, key=str):
            n = seen[k]
            print('   %-22s n=%-4d supported %3d (%5.1f%%)' % (str(k), n, d[(k, GOOD)], 100*d[(k, GOOD)]/n))
    split('BY POPULATION (representative vs original pilot):', lambda r: r['meta'].get('population'))
    split('BY SOURCE (firsthand vs review-reported):', lambda r: r['meta'].get('source_remove'))
    split('BY AMBIGUITY FLAG:', lambda r: 'ambiguous' if r['meta'].get('ambiguous') else 'unambiguous')
    split('BY VALIDATOR (reader severity -- a check on the metric itself):', lambda r: r['validator'])

    # population-weighted: each stratum contributes its true share
    if strata:
        print('\nPOPULATION-WEIGHTED (strata reweighted to their corpus share):')
        num = den = 0.0
        for r in rows:
            k = (r['meta'].get('population'), r['meta'].get('source_remove'), bool(r['meta'].get('ambiguous')))
            w = strata.get(str(k)) or strata.get('|'.join(map(str, k))) or None
            if w is None: continue
            for verd in r['levels'].values():
                num += w * (verd == GOOD); den += w
        if den: print('   weighted fidelity = %.1f%% supported' % (100*num/den))
        else:   print('   (stratum weights in SAMPLE.json not keyed as expected; raw figures above stand)')

    rec_worst = collections.Counter()
    for r in rows:
        if not r['levels']: continue
        rec_worst[max(r['levels'].values(), key=lambda v: SEV.get(v, 9))] += 1
    n = sum(rec_worst.values())
    print('\nRECORDS BY WORST LEVEL (n=%d):' % n)
    for k in ORDER:
        if rec_worst[k]: print('   %-16s %3d  (%5.1f%%)' % (k, rec_worst[k], 100*rec_worst[k]/n))
    att = [r['attribution_ok'] for r in rows if r['attribution_ok'] is not None]
    pl = [r['pair_link_ok'] for r in rows if isinstance(r['pair_link_ok'], bool)]
    if att: print('\n   attribution correct   %d/%d (%.0f%%)' % (sum(bool(x) for x in att), len(att), 100*sum(bool(x) for x in att)/len(att)))
    if pl:  print('   pair link correct     %d/%d (%.0f%%)' % (sum(pl), len(pl), 100*sum(pl)/len(pl)))
    return 0

if __name__ == '__main__':
    sys.exit(main())
