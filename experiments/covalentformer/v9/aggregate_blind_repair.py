#!/usr/bin/env python3
"""Aggregate the blinded original-vs-repaired rescore and emit the transition matrix.

Scorers wrote three different container shapes (list of items; dict keyed by item_id; levels as
dicts or bare strings). Shape assumptions have produced several false readings in this campaign,
so this normalises defensively and PRINTS how many items it actually parsed, making an undercount
visible instead of silent.
"""
import json, glob, collections, sys

def iter_items(blob):
    """Yield (item_id, entry) from whatever container the scorer used."""
    for key in ('items', 'records', 'scores', 'verdicts'):
        arr = blob.get(key) if isinstance(blob, dict) else None
        if isinstance(arr, list):
            for e in arr:
                if isinstance(e, dict):
                    yield e.get('item_id') or e.get('record_id'), e
            return
        if isinstance(arr, dict):
            for k, e in arr.items():
                if isinstance(e, dict):
                    yield k, e
            return

def verdict_of(d):
    if isinstance(d, str): return d.strip().lower() or None
    if isinstance(d, dict):
        v = d.get('verdict') or d.get('classification')
        return str(v).strip().lower() if v else None
    return None

def levels_of(entry):
    lv = entry.get('levels') or {}
    if isinstance(lv, list):
        lv = {d.get('level', i): d for i, d in enumerate(lv) if isinstance(d, dict)}
    out = {}
    if isinstance(lv, dict):
        for n, d in lv.items():
            v = verdict_of(d)
            if v: out[str(n).lower()] = v
    return out

def main():
    KEY = {it['item_id']: it for it in
           json.load(open('data/v9_repair/blind/ARM_KEY_DO_NOT_SHIP.json'))['items']}
    ORIG = {}
    for f in sorted(glob.glob('data/v9_faithfulness/verdicts/*.json')):
        for rid, e in iter_items(json.load(open(f))):
            for L, v in levels_of(e).items(): ORIG[(rid, L)] = v

    new = {}; attrib = {}
    for f in sorted(glob.glob('data/v9_repair/blind/scores_*.json')):
        n0 = len(new)
        for iid, e in iter_items(json.load(open(f))):
            if not iid: continue
            new[iid] = levels_of(e)
            if e.get('attribution_ok') is not None: attrib[iid] = bool(e['attribution_ok'])
        print('   parsed %-16s %d items' % (f.split('/')[-1], len(new) - n0))

    print('\nBLIND RESCORE: %d of %d items parsed\n' % (len(new), len(KEY)))
    arm = collections.Counter(); sup = collections.Counter(); bylv = collections.Counter()
    for iid, levels in new.items():
        k = KEY.get(iid)
        if not k: continue
        for L, v in levels.items():
            arm[k['arm']] += 1; sup[k['arm']] += (v == 'supported')
            bylv[(k['arm'], L)] += 1
            if v == 'supported': bylv[(k['arm'], L, 's')] += 1
    print('%-12s %8s %16s' % ('arm', 'levels', 'supported'))
    for a in ('original', 'repaired'):
        if arm[a]: print('%-12s %8d %10d (%5.1f%%)' % (a, arm[a], sup[a], 100*sup[a]/arm[a]))
    if arm['original'] and arm['repaired']:
        print('%-12s %8s %10s %+.1f pp' % ('DELTA', '', '', 100*sup['repaired']/arm['repaired'] - 100*sup['original']/arm['original']))

    print('\nby level:            original             repaired')
    for L in ('objective', 'hypothesis', 'strategy', 'constraints'):
        o, r = bylv[('original', L)], bylv[('repaired', L)]
        if not (o or r): continue
        so, sr = bylv[('original', L, 's')], bylv[('repaired', L, 's')]
        print('   %-13s %8s %-9s %8s %s' % (L,
              '%d/%d' % (so, o) if o else '-', '(%3.0f%%)' % (100*so/o) if o else '',
              '%d/%d' % (sr, r) if r else '-', '(%3.0f%%)' % (100*sr/r) if r else ''))

    T = collections.Counter()
    for iid, levels in new.items():
        k = KEY.get(iid)
        if not k or k['arm'] != 'repaired': continue
        for L, v in levels.items():
            o = ORIG.get((k['src_record'], L))
            if o: T[(o, 'sup' if v == 'supported' else 'def')] += 1
    print('\nTRANSITION MATRIX (original verdict -> blind verdict on the REPAIRED arm):')
    print('   %-18s %20s %18s' % ('original verdict', 'repaired supported', 'still defective'))
    for o in ('supported', 'overstated', 'retrospective', 'unsupported'):
        a, b = T[(o, 'sup')], T[(o, 'def')]
        if a + b: print('   %-18s %20d %18d' % (o, a, b))
    g = sum(T[(o, 'sup')] for o in ('overstated', 'retrospective', 'unsupported'))
    l = T[('supported', 'def')]
    print('\n   defects corrected %d | previously-supported broken %d | NET %+d' % (g, l, g - l))

    # control: records whose repaired arm is IDENTICAL should score the same in both arms
    same = [iid for iid, k in KEY.items() if k['arm'] == 'repaired' and not k['changed']]
    ca = cb = 0
    for iid in same:
        k = KEY[iid]
        twin = next((j for j, kk in KEY.items()
                     if kk['src_record'] == k['src_record'] and kk['arm'] == 'original'), None)
        if iid in new and twin in new:
            for L in set(new[iid]) & set(new[twin]):
                ca += 1; cb += (new[iid][L] == new[twin][L])
    if ca:
        print('\nNEGATIVE CONTROL (records where both arms are byte-identical):')
        print('   %d/%d level-judgements agree (%.0f%%) -- disagreement here is pure reader noise'
              % (cb, ca, 100*cb/ca))
    if attrib:
        ok = sum(attrib.values())
        print('\n   attribution_ok: %d/%d (%.0f%%)' % (ok, len(attrib), 100*ok/len(attrib)))
    return 0

if __name__ == '__main__':
    sys.exit(main())
