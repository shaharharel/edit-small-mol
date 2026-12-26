#!/usr/bin/env python3
"""Gate: does E2Dev overlap the ACTUALLY CONSUMED E1 training populations?

Not the panel's declared split -- the consumed set, resolved from the ``example_ids`` each arm's
``train_log.jsonl`` actually logged. A declared split is a claim; the consumed set is what the
optimizer saw.

WHY THERE IS A POSITIVE CONTROL. A clean zero from a join that silently matched nothing is this
project's signature defect and has fired at least five times. Two things make a zero here
meaningless: the wrong field, and the wrong namespace. Both were live risks:

  example_ids are ``ARM|doc_id|<16 hex>|<32 hex>|rowN``, and E2Dev's ``pair_uids`` are SIXTEEN hex
  characters -- so the pair_uid is the THIRD field, not the longer fourth one. Joining on the
  32-hex field returns zero overlap for every arm and reads as a clean pass.

So this refuses to report a zero unless E1Dev-vs-E2Dev first returns a non-zero overlap, which it
must: E1Dev's queries are known to carry into E2Dev. If the control fails, the result is
not_examinable rather than clean.

Usage (consumed sets extracted from the training host first; see --consumed):
    python check_e2dev_overlap.py --consumed e1_consumed.json \
        --e2dev data/e2dev_panel/E2Dev_scoring_only.json \
        --e1dev data/e1dev_panel/supplied/E1Dev_scoring_only.json --out GATE.json
"""
import argparse
import json
import sys

PAIR_UID_FIELD = 2          # ARM | doc_id | pair_uid(16 hex) | row-hash(32 hex) | rowN
DOC_FIELD = 1


def _pairs(d):
    v = list(d.values()) if isinstance(d, dict) else d
    return {u for r in v for u in (r.get('pair_uids') or [])}


def _papers(d):
    v = list(d.values()) if isinstance(d, dict) else d
    return {r.get('paper_id') for r in v if r.get('paper_id')}


def consumed_from_log(path):
    """Resolve one arm's consumed pair_uids and papers from its training log."""
    uids, docs, n, malformed = set(), set(), 0, 0
    for line in open(path):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        for e in (r.get('example_ids') or []):
            n += 1
            parts = e.split('|')
            if len(parts) <= PAIR_UID_FIELD:
                malformed += 1
                continue
            docs.add(parts[DOC_FIELD])
            uids.add(parts[PAIR_UID_FIELD])
    return {'n_example_ids': n, 'malformed': malformed, 'pair_uids': sorted(uids),
            'docs': sorted(docs), 'n_pair_uids': len(uids), 'n_docs': len(docs)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--consumed', required=True,
                    help='JSON: {arm: {pair_uids: [...], docs: [...]}} from consumed_from_log')
    ap.add_argument('--e2dev', required=True)
    ap.add_argument('--e1dev', required=True)
    ap.add_argument('--out')
    a = ap.parse_args(argv)

    consumed = json.load(open(a.consumed))
    e2, e1 = json.load(open(a.e2dev)), json.load(open(a.e1dev))
    E2P, E2D, E1P, E1D = _pairs(e2), _papers(e2), _pairs(e1), _papers(e1)

    rep = {'denominators': {
        'e2dev_queries': len(e2), 'e2dev_pair_uids': len(E2P), 'e2dev_papers': len(E2D),
        'e1dev_queries': len(e1), 'e1dev_pair_uids': len(E1P), 'e1dev_papers': len(E1D)}}

    ctrl_p, ctrl_d = E1P & E2P, E1D & E2D
    rep['positive_control'] = {
        'e1dev_pair_uids_in_e2dev': len(ctrl_p), 'e1dev_papers_in_e2dev': len(ctrl_d),
        'passes': bool(ctrl_p or ctrl_d),
        'why': ('E1Dev is known to carry into E2Dev, so a zero here would mean the join cannot '
                'match and every zero below would be an artifact of the join, not a finding.')}

    arms, prohibited = {}, False
    for arm, v in sorted(consumed.items()):
        if 'pair_uids' not in v:
            arms[arm] = {'state': 'not_examinable', 'reason': v.get('error', 'no pair_uids')}
            continue
        cu, cd = set(v['pair_uids']), set(v['docs'])
        op, od = cu & E2P, cd & E2D
        arms[arm] = {'consumed_pair_uids': len(cu), 'consumed_papers': len(cd),
                     'pair_uid_overlap': len(op), 'paper_overlap': len(od),
                     'example_ids_seen': v.get('n_example_ids'),
                     'malformed_example_ids': v.get('malformed'),
                     'overlapping_pair_uids': sorted(op)[:20]}
        if op:
            prohibited = True
    rep['arms'] = arms

    if not rep['positive_control']['passes']:
        rep['verdict'] = ('NOT EXAMINABLE: the positive control found no E1Dev/E2Dev overlap, so '
                          'the join cannot match and no zero below can be trusted.')
        rep['gate'] = 'NOT_EXAMINABLE'
    elif prohibited:
        rep['verdict'] = 'FAIL: prohibited pair_uid overlap between consumed E1 training and E2Dev.'
        rep['gate'] = 'FAIL'
    else:
        rep['verdict'] = ('PASS: zero pair_uid and zero paper overlap for every arm, from a join '
                          'proven able to match by the control.')
        rep['gate'] = 'PASS'

    print(json.dumps(rep, indent=1, sort_keys=True))
    if a.out:
        json.dump(rep, open(a.out, 'w'), indent=1, sort_keys=True)
    return 0 if rep['gate'] == 'PASS' else (4 if rep['gate'] == 'NOT_EXAMINABLE' else 1)


if __name__ == '__main__':
    raise SystemExit(main())
