#!/usr/bin/env python3
"""Aggregate faithfulness verdicts, scoring each reasoning LEVEL independently.

An unsupported hypothesis does not invalidate a legitimate objective, so levels are counted
separately and records are additionally classified by their worst level. Results are reported
raw and population-weighted: the 36 episodes were drawn from six strata of unequal size, so the
raw mean is not an estimate of the corpus.

THE WEIGHTED FIGURE IS NOT OPTIONAL BY ACCIDENT. This script used to fall through to
"(stratum weights in SAMPLE.json not keyed as expected; raw figures above stand)" and exit 0 --
and, when `strata` was absent entirely, it printed no weighted line at all while the docstring
above went on promising one. Either way the reader got a raw mean presented as the result, with
no indication that the corpus estimate had quietly been dropped. That is an unmeasured path that
can move a headline number. It now RAISES. If no corpus estimate is wanted, say so with
`--unweighted`, which labels the output accordingly.
"""
import argparse, json, glob, collections, sys


class WeightError(ValueError):
    """A population-weighted figure was asked for and the weights are not usable."""

GOOD = 'supported'
ORDER = ['supported', 'overstated', 'retrospective', 'unsupported', 'unverifiable']
SEV = {'supported': 0, 'unverifiable': 1, 'overstated': 2, 'retrospective': 3, 'unsupported': 4}

def stratum_key(meta):
    """The stratum a record belongs to, or a RAISE naming the missing field.

    The fields are named here. `meta.get('population')` returned None on every real record (the
    field is `src`), so every weight lookup missed and the weighted figure silently became either
    nothing at all or a mean over whichever rows happened to match.
    """
    missing = [k for k in ('src', 'source_remove') if meta.get(k) is None]
    if missing:
        raise WeightError('record %r has no %s, so its stratum cannot be identified; a stratum '
                          'that cannot be identified must not be silently dropped from a '
                          'population-weighted mean'
                          % (meta.get('episode_id') or meta.get('record_id'), ' / '.join(missing)))
    return (meta['src'], meta['source_remove'], bool(meta.get('ambiguous')))


def lookup_weight(strata, key):
    """The stratum's corpus weight, trying both spellings, or a RAISE. Never None-and-continue."""
    for k in (str(key), '|'.join(map(str, key)), str(list(key))):
        if k in strata:
            return float(strata[k])
    raise WeightError('stratum %r is not keyed in SAMPLE.json["strata"] (tried %r). Skipping it '
                      'silently drops those records from the weighted mean and the printed '
                      'figure does not say so. Fix the keys, or pass --unweighted.'
                      % (key, [str(key), '|'.join(map(str, key))]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--sample', default='data/v9_faithfulness/SAMPLE.json')
    ap.add_argument('--verdicts', default='data/v9_faithfulness/verdicts/*.json')
    ap.add_argument('--unweighted', action='store_true',
                    help='report the RAW level fidelity only, and label it as not a corpus '
                         'estimate. Without this flag, unusable stratum weights RAISE.')
    a = ap.parse_args(argv)
    s = json.load(open(a.sample))
    meta = {r['record_id']: r for r in s['records']}
    strata = s.get('strata') or {}
    rows = []
    for f in sorted(glob.glob(a.verdicts)):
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

    # population-weighted: each stratum contributes its true share. No silent fallback.
    print()
    print(weighted_fidelity_line(rows, strata, unweighted=a.unweighted))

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

def weighted_fidelity_line(rows, strata, unweighted=False):
    """The population-weighted level fidelity, or an explicit refusal. Never a silent fallback.

    Returns the line to print. Raises WeightError when a corpus estimate was asked for (the
    default) and the weights cannot supply one.
    """
    if unweighted:
        return ('NOT POPULATION-WEIGHTED (--unweighted): the figures above are RAW means over an\n'
                '   unequally-sampled set of strata and are NOT an estimate of the corpus.')
    if not strata:
        raise WeightError(
            'SAMPLE.json carries no `strata` weights, so no population-weighted fidelity can be '
            'computed. The raw mean above is NOT a corpus estimate and must not stand in for one: '
            'the 36 episodes came from six strata of unequal size. Add the weights, or ask for '
            'the raw figure explicitly with --unweighted.')
    num = den = 0.0
    for r in rows:
        w = lookup_weight(strata, stratum_key(r['meta']))
        for verd in r['levels'].values():
            num += w * (verd == GOOD)
            den += w
    if not den:
        raise WeightError('every stratum weight resolved to zero; a weighted fidelity over zero '
                          'total weight is not a number and must not print as one')
    return ('POPULATION-WEIGHTED (strata reweighted to their corpus share):\n'
            '   weighted fidelity = %.1f%% supported' % (100 * num / den))


if __name__ == '__main__':
    sys.exit(main())
