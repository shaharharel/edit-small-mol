#!/usr/bin/env python3
"""Nested publication-level subsets of the uncapped E2 training panel.

~10 / 25 / 50 / 100% of the eligible population, NESTED (each a superset of the smaller) and cut
at the PUBLICATION level so no publication straddles two subsets. The monitor and evaluation
panels are NOT touched: the subsets vary training data only, or the curve measures two things.

WHY A PREFIX AND NOT A SAMPLE. Publications are shuffled once under the seed and the subsets are
PREFIXES of that one order. Nesting is then a property of the construction rather than something
to verify afterwards and hope for -- drawing each subset independently would make the 25% run
trained on data the 50% run never saw, and a scaling curve built from those is not a curve.

WHAT IS COUNTED. The target fraction is of RECORDS, not of publications, because records are what
the optimizer consumes; publication counts land where they land and are reported. A publication
is indivisible, so the realized fraction never hits the target exactly, and the realized value is
printed beside the target rather than the target being quoted as though achieved.

EARLY STOPPING RUNS INDEPENDENTLY PER SUBSET. Each run finds its own best checkpoint; they do not
share a budget. That makes this an INDEPENDENTLY-OPTIMIZED comparison, not a matched-compute one,
and the two answer different questions: collapsing them is how a scaling claim gets made from a
compute difference.
"""
import argparse, collections, hashlib, json, os, random, sys

FRACTIONS = (0.10, 0.25, 0.50, 1.00)


def pub_of(row):
    """The publication a row belongs to. Absent is an ERROR, never a bucket."""
    for k in ('paper_id', 'publication_id', 'doc_id'):
        v = row.get(k)
        if v:
            return v
    raise ValueError('row carries no publication id (keys: %s); refusing to assign it to a '
                     'subset, because an unassigned row silently joins whichever bucket a '
                     'default puts it in' % ','.join(sorted(row)[:12]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--records', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--seed', type=int, default=20261222)
    a = ap.parse_args(argv)

    rows = [json.loads(l) for l in open(a.records) if l.strip()]
    by_pub = collections.OrderedDict()
    for r in rows:
        by_pub.setdefault(pub_of(r), []).append(r)
    pubs = list(by_pub)
    random.Random(a.seed).shuffle(pubs)
    total = len(rows)

    os.makedirs(a.out_dir, exist_ok=True)
    built, prev_pubs = [], set()
    print('panel %s: %d rows over %d publications' % (a.records, total, len(pubs)))
    print()
    print('%-8s %-8s %10s %10s %8s %9s' % ('target', 'realized', 'rows', 'pubs', 'nested', 'sha256'))
    for frac in FRACTIONS:
        want = frac * total
        take, n = [], 0
        for p in pubs:
            if n >= want and frac < 1.0:
                break
            take.append(p)
            n += len(by_pub[p])
        sel = set(take)
        assert prev_pubs <= sel, 'NESTING VIOLATED at %.2f' % frac
        out_rows = [r for p in take for r in by_pub[p]]
        path = os.path.join(a.out_dir, 'train_frac%03d.jsonl' % round(frac * 100))
        with open(path, 'w') as fh:
            for r in out_rows:
                fh.write(json.dumps(r, sort_keys=True) + '\n')
        h = hashlib.sha256(open(path, 'rb').read()).hexdigest()[:16]
        print('%-8s %-8s %10d %10d %8s %9s'
              % ('%.0f%%' % (100 * frac), '%.1f%%' % (100.0 * len(out_rows) / total),
                 len(out_rows), len(take), 'OK' if prev_pubs <= sel else 'FAIL', h))
        built.append({'target_fraction': frac,
                      'realized_fraction': round(len(out_rows) / float(total), 5),
                      'rows': len(out_rows), 'publications': len(take),
                      'path': path, 'sha256': h,
                      'nested_in_next': None})
        prev_pubs = sel

    # PROVE nesting by row identity, not only by publication set
    print()
    print('nesting verified by ROW MEMBERSHIP (not only by publication set):')
    sets = []
    for b in built:
        sets.append({json.dumps(json.loads(l), sort_keys=True)
                     for l in open(b['path'])})
    ok = True
    for i in range(len(sets) - 1):
        issub = sets[i] <= sets[i + 1]
        ok &= issub
        print('  frac%03d subset of frac%03d: %s (%d of %d rows)'
              % (round(built[i]['target_fraction'] * 100),
                 round(built[i + 1]['target_fraction'] * 100),
                 'YES' if issub else 'NO', len(sets[i]), len(sets[i + 1])))
        built[i]['nested_in_next'] = bool(issub)
    # publication disjointness across the increments
    print()
    incr = []
    for i in range(len(built)):
        p_i = {pub_of(json.loads(l)) for l in open(built[i]['path'])}
        incr.append(p_i)
    for i in range(len(incr) - 1):
        added = incr[i + 1] - incr[i]
        print('  frac%03d adds %d publication(s); overlap with the smaller subset: %d'
              % (round(built[i + 1]['target_fraction'] * 100), len(added),
                 len(added & incr[i])))
    man = {'source_panel': a.records, 'source_rows': total,
           'source_publications': len(pubs), 'seed': a.seed, 'subsets': built,
           'nesting_all_verified': ok,
           'comparison_type': 'INDEPENDENTLY_OPTIMIZED (early stopping per run), '
                              'NOT matched-compute',
           'monitor_unchanged': 'the monitor and evaluation panels are not written by this '
                                'script; the subsets vary training data only'}
    json.dump(man, open(os.path.join(a.out_dir, 'SCALING_SUBSETS.json'), 'w'),
              indent=1, sort_keys=True)
    print('\nnesting_all_verified: %s' % ok)
    return 0 if ok else 2


if __name__ == '__main__':
    sys.exit(main())
