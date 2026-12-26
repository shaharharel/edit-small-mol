"""Quantify the named conservative quarantine fallback, by split.

The original W4 inputs (PROPOSED_CORRECTIONS.jsonl, w4_readings.csv, w4_sample.json) are
absent. The fallback excludes the publications implicated in the identity/structural
records of the RECORDED quarantine, rather than reconstructing the inputs: the records
survive inside QUARANTINE.json but WITHOUT their `applied` field, so rebuilding the input
would mean synthesising a field the guard checks and feeding back `resolved_pairs`, which
is the output of the stage being bypassed.

This measures the fallback's scope. It does not apply it.

NOTE ON WHAT IS BEING COUNTED. `is_identity_or_structural` selects 17 of 31 records over
14 distinct publications. The other 14 records are unit-label, attribution and reasoning
classes, deliberately out of scope for a STRUCTURAL fallback: an exclusion justified by
structure must not quietly carry unit-label corrections with it.
"""
import collections
import json
import os
import sys

PANELS = 'data/covf_v93_panels'
QUAR = os.path.join(PANELS, 'QUARANTINE.json')
SPLIT_ENV = 'SARSMITH_SPLIT_ASSIGNMENT'


def main():
    sp = os.environ.get(SPLIT_ENV)
    if not sp or not os.path.exists(sp):
        print('REFUSED: set %s to SPLIT_ASSIGNMENT.json (absent from the working tree;\n'
              '         recoverable from SARsmith_recovery_20261225.zip::E1/panel/)' % SPLIT_ENV)
        return 2
    if not os.path.exists(QUAR):
        print('REFUSED: %s absent -- nothing to scope' % QUAR)
        return 2

    assign = json.load(open(sp))['assignment']
    q = json.load(open(QUAR))
    recs = q['records']

    # The guard this fallback exists because of: the field is gone.
    has_applied = sum(1 for r in recs if 'applied' in r)
    print('records %d | carrying `applied` %d | top-level all_applied_false %r'
          % (len(recs), has_applied, q.get('all_applied_false')))
    if has_applied == 0:
        print('  -> the input CANNOT be reconstructed from this artifact without '
              'synthesising `applied`.')

    ids = [r for r in recs if r.get('is_identity_or_structural')]
    papers = sorted({r['paper_id'] for r in ids})
    assert len(ids) == q['n_identity_or_structural'], 'record scan disagrees with the summary field'
    print('\nSCOPE: %d identity/structural records over %d publications' % (len(ids), len(papers)))
    print('OUT OF SCOPE: %d records in %d other classes'
          % (len(recs) - len(ids), len({r.get('class') for r in recs if not r.get('is_identity_or_structural')})))

    print('\nassignment covers %d publications: %s'
          % (len(assign), dict(collections.Counter(assign.values()))))

    by, absent = collections.Counter(), []
    for p in papers:
        s = assign.get(p)
        # Absent and present-with-a-label are different states; never collapse to a split.
        (absent.append(p) if s is None else by.__setitem__(s, by[s] + 1))
    print('\nTHE %d PUBLICATIONS BY SPLIT' % len(papers))
    totals = collections.Counter(assign.values())
    for s in ('train', 'validation', 'test'):
        n = by.get(s, 0)
        print('  %-11s %2d of %4d  = %.2f%% of that split' % (s, n, totals[s], 100.0 * n / totals[s]))
    print('  ABSENT FROM ASSIGNMENT: %d %s' % (len(absent), absent))

    print('\nquarantined pair_uids (NOT the fallback; the recorded per-pair exclusion):')
    qp = q.get('quarantined_pair_uids') or {}
    # A dict keyed by engine: len() of it is the number of ENGINES, not of pair_uids.
    print('  engines %d | pair_uids %d  %s'
          % (len(qp), sum(len(v) for v in qp.values()),
             {k: len(v) for k, v in qp.items()}))

    if by.get('test', 0) > by.get('train', 0):
        print('\nFLAG: the fallback removes MORE TEST publications than TRAIN ones.')
        print('      It is therefore a change to the sealed benchmark\'s composition, not')
        print('      primarily a training-data decision, and must be recorded as such.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
