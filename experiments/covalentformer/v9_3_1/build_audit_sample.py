#!/usr/bin/env python3
"""Draw the 200-pair audit sample and write BLINDED auditor packets.

Binding blinding rule (AUDIT_200_SPEC.md s2): no auditor packet may carry
pair_uid-keyed quarantine status, scope, reason strings, sweep tier or
flagged_labels. The frozen predictions are joined to adjudication ONLY at
scoring time. Stratification therefore happens here, in the sampler, and the
stratum label is written to the ANSWER-SIDE index only -- never into a packet.

Strata serve two questions at once:
  cohort  : fresh (production estimate) vs matched (v9.2 comparison)
  predicted: whether the frozen detector-only quarantine flags the pair
             (needed for precision AND recall; at ~5% base rate an unstratified
              200 would give too few predicted-faulty records to estimate
              precision at all)
"""
import argparse, csv, collections, hashlib, json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import integrity as IG            # noqa: E402  (Fix 3: deterministic integrity assertions)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default='data/v9_3_run_export/v9_2_all_pairs.csv')
    ap.add_argument('--frozen', default='data/v9_3_run/QUARANTINE_PREDICTIONS.run.frozen.json')
    ap.add_argument('--cohort-v92', default='data/v9_repr100/workspaces/*/out/*__a.json')
    ap.add_argument('--out', default='data/v9_3_audit200')
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--n-double', type=int, default=40)
    ap.add_argument('--auditors', type=int, default=10)
    ap.add_argument('--seed', type=int, default=20261219)
    a = ap.parse_args()

    import glob
    matched = {os.path.basename(f).split('__')[0] for f in glob.glob(a.cohort_v92)}
    rows = list(csv.DictReader(open(a.pairs)))
    froz = json.load(open(a.frozen))
    REMOVING = set(froz['removing_scopes'])
    pred = {p['pair_uid']: p for p in froz['predictions']}

    for r in rows:
        uid = '%s/%s/%s' % (r.get('paper_id'), r.get('episode_id'), r.get('pair_index') or r.get('pair_id') or '')
        r['_uid'] = uid
    # the export may not spell uid the same way; fall back to the frozen keys' shape
    if not any(r['_uid'] in pred for r in rows):
        for r in rows:
            r['_uid'] = r.get('pair_uid') or r['_uid']
    # FIX 3: join completeness is ASSERTED, not printed. `hit == 0 -> return 2` caught only the
    # total failure; a join that lost most of its right side still drew a sample, because every
    # unjoined row silently became `predicted_clean` and the stratum populations looked plausible.
    hit = sum(1 for r in rows if r['_uid'] in pred)
    print('pairs: %d | frozen predictions: %d | uid join hits: %d' % (len(rows), len(pred), hit))
    IG.require_nonempty(rows, 'pairs CSV rows')
    IG.require_nonempty(pred, 'frozen quarantine predictions')
    IG.require_columns(list(rows[0].keys()), ['pair_uid', 'paper_id'], 'pairs CSV schema')
    # Every frozen PREDICTION must find its pair. The reverse does not hold: most pairs carry no
    # prediction, which is the point of a ~5% base rate.
    IG.require_join(pred.keys(), [r['_uid'] for r in rows],
                    'frozen predictions -> pairs CSV')

    def stratum(r):
        p = pred.get(r['_uid'])
        flagged = bool(p and p['scope'] in REMOVING)
        coh = 'matched' if r.get('paper_id') in matched else 'fresh'
        return '%s__%s' % (coh, 'predicted_faulty' if flagged else 'predicted_clean')

    by = collections.defaultdict(list)
    for r in rows:
        by[stratum(r)].append(r)
    print('\nstratum populations:')
    for k in sorted(by): print('   %-28s %5d' % (k, len(by[k])))

    # allocation: half the sample to each cohort; within a cohort take as many
    # predicted-faulty as exist up to 40, rest predicted-clean.
    rnd = random.Random(a.seed)
    want = {}
    for coh in ('fresh', 'matched'):
        nf = min(40, len(by['%s__predicted_faulty' % coh]))
        want['%s__predicted_faulty' % coh] = nf
        want['%s__predicted_clean' % coh] = a.n // 2 - nf
    picked = []
    for k, n in want.items():
        pool = by[k][:]
        rnd.shuffle(pool)
        if n > len(pool):
            print('   NOTE %s: wanted %d, only %d available' % (k, n, len(pool)))
            n = len(pool)
        for r in pool[:n]:
            r['_stratum'] = k
            picked.append(r)
    print('\nsampled: %d' % len(picked))
    for k in sorted(want): print('   %-28s %3d' % (k, sum(1 for r in picked if r['_stratum'] == k)))

    os.makedirs(a.out, exist_ok=True)
    # ---- ANSWER-SIDE index (stratum + prediction). NEVER shipped to auditors.
    with open(os.path.join(a.out, 'SAMPLE_INDEX_DO_NOT_SHIP.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['pair_uid', 'paper_id', 'stratum', 'predicted_scope', 'predicted_reasons'])
        for r in picked:
            p = pred.get(r['_uid']) or {}
            w.writerow([r['_uid'], r.get('paper_id'), r['_stratum'],
                        p.get('scope', ''), ';'.join(p.get('reasons', []))])

    # ---- BLINDED packets
    DROP = {'_stratum'}
    rnd.shuffle(picked)
    doubles = picked[:a.n_double]
    assign = collections.defaultdict(list)
    for i, r in enumerate(picked):
        assign[i % a.auditors].append(r)
    for i, r in enumerate(doubles):                       # second, independent reading
        assign[(i % a.auditors + a.auditors // 2) % a.auditors].append(dict(r, _second=True))

    nship = 0
    for k, recs in assign.items():
        d = os.path.join(a.out, 'auditors', 'a%02d' % k, 'in')
        os.makedirs(d, exist_ok=True)
        out = []
        for r in recs:
            rec = {kk: vv for kk, vv in r.items() if kk not in DROP and not kk.startswith('_')}
            rec['pair_uid'] = r['_uid']
            rec['second_reading'] = bool(r.get('_second'))
            out.append(rec)
        json.dump(out, open(os.path.join(d, 'records.json'), 'w'), indent=1)
        nship += len(out)
    # blinding assertion
    blob = open(os.path.join(a.out, 'auditors', 'a00', 'in', 'records.json')).read()
    for bad in ('quarantine', 'sweep_flagged', 'flagged_labels', 'tier_strong', 'normalise_only'):
        assert bad not in blob, 'BLINDING VIOLATED: %r reached an auditor packet' % bad
    print('\nauditor packets: %d readings across %d auditors (%d of them second readings)'
          % (nship, a.auditors, len(doubles)))
    print('blinding assertion: PASSED (no quarantine term in a packet)')
    json.dump({'seed': a.seed, 'n': len(picked), 'n_double': len(doubles),
               'auditors': a.auditors, 'strata': {k: sum(1 for r in picked if r['_stratum'] == k)
                                                  for k in want},
               'frozen_predictions_sha256': hashlib.sha256(open(a.frozen, 'rb').read()).hexdigest()},
              open(os.path.join(a.out, 'SAMPLE_MANIFEST.json'), 'w'), indent=1)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
