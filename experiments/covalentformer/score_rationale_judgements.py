#!/usr/bin/env python
"""Join blinded rationale verdicts back to the arm key and report per-arm rates.

READ THE REFERENCE ROW FIRST. The packet carries the papers' own rationales, unlabelled, so
whatever they score is the ceiling this task allows. An arm at 0.45 against a reference at 0.50 is
near the ceiling; the same arm against a reference at 0.90 is not. The earlier cohort round
reported `explanation sound 0.08` with no such anchor and the number could not be acted on.

WHAT IS NOT CLAIMED. Judges are language models reading a contact table, not chemists at a bench
([[cohort_judgement_round_results]] found model labellers agreed on `would_make` 0.61 while
`explanation sound` was 0.08). Differences BETWEEN arms on one rubric are the signal; absolute
levels are not a bench result. Each batch was judged by a different agent, so a per-batch census
is printed: if one batch's design-rate is wildly off the others, that is judge variance and the
arm comparison inside each batch is what to trust.

    python experiments/covalentformer/score_rationale_judgements.py \
        --verdicts 'data/v6_judge/verdicts/*.jsonl' --key data/v6_judge/rationale_KEY.json
"""
from __future__ import annotations

import argparse
import collections
import glob
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--verdicts', required=True, help='glob of verdict jsonl files')
    ap.add_argument('--key', required=True)
    ap.add_argument('--out')
    a = ap.parse_args()

    key = {k['item_id']: k for k in json.load(open(a.key))}
    seen, dup, batch_of = {}, 0, {}
    for p in sorted(glob.glob(a.verdicts)):
        b = p.rsplit('/', 1)[-1].replace('.jsonl', '')
        for line in open(p):
            line = line.strip()
            if not line:
                continue
            try:
                v = json.loads(line)
            except json.JSONDecodeError:
                continue
            i = v.get('item_id')
            if i not in key:
                continue
            if i in seen:
                dup += 1
                continue
            seen[i] = v
            batch_of[i] = b

    arms = collections.defaultdict(lambda: collections.Counter())
    for i, v in seen.items():
        arm = key[i]['arm']
        c = arms[arm]
        c['n'] += 1
        c['design'] += v.get('intent_kind') == 'design'
        c['outcome'] += v.get('intent_kind') == 'outcome'
        c['neither'] += v.get('intent_kind') == 'neither'
        c['match_yes'] += v.get('matches_edit') == 'yes'
        c['match_partly'] += v.get('matches_edit') == 'partly'
        c['pursue'] += v.get('would_pursue') == 'yes'
        sc = v.get('structural_claim')
        c['claim_any'] += sc in ('supported', 'contradicted', 'unverifiable')
        c['claim_supported'] += sc == 'supported'
        c['claim_contradicted'] += sc == 'contradicted'
        c['claim_unverifiable'] += sc == 'unverifiable'
        # the pair that matters: a design reason that actually describes the molecule made
        c['design_and_match'] += (v.get('intent_kind') == 'design'
                                  and v.get('matches_edit') == 'yes')

    print('judged %d of %d items (%d duplicate ids ignored)\n' % (len(seen), len(key), dup))
    hdr = ('%-11s %5s | %7s %7s %7s | %8s %8s | %7s | %8s'
           % ('arm', 'n', 'design%', 'outcome%', 'neither%', 'match%', '+partly%',
              'pursue%', 'd+match%'))
    print(hdr)
    print('-' * len(hdr))
    # reference first: it is the calibration floor, not just another row
    for arm in (['REFERENCE'] + sorted(k for k in arms if k != 'REFERENCE')):
        if arm not in arms:
            continue
        c = arms[arm]
        n = c['n'] or 1
        print('%-11s %5d | %6.1f%% %6.1f%% %6.1f%% | %7.1f%% %7.1f%% | %6.1f%% | %7.1f%%'
              % (arm, c['n'], 100 * c['design'] / n, 100 * c['outcome'] / n,
                 100 * c['neither'] / n, 100 * c['match_yes'] / n,
                 100 * (c['match_yes'] + c['match_partly']) / n,
                 100 * c['pursue'] / n, 100 * c['design_and_match'] / n))

    print('\nstructural claims (only arms that make any):')
    for arm in (['REFERENCE'] + sorted(k for k in arms if k != 'REFERENCE')):
        c = arms.get(arm)
        if not c or not c['claim_any']:
            continue
        ca = c['claim_any']
        print('  %-11s claims %3d of %3d rows | supported %5.1f%% | contradicted %5.1f%% '
              '| unverifiable %5.1f%%'
              % (arm, ca, c['n'], 100 * c['claim_supported'] / ca,
                 100 * c['claim_contradicted'] / ca, 100 * c['claim_unverifiable'] / ca))

    # judge variance: each batch had a different agent
    per_b = collections.defaultdict(lambda: collections.Counter())
    for i, v in seen.items():
        per_b[batch_of[i]]['n'] += 1
        per_b[batch_of[i]]['design'] += v.get('intent_kind') == 'design'
    print('\nper-batch design rate (judge variance check):')
    print('  ' + '  '.join('%s %.0f%%(n=%d)' % (b, 100 * c['design'] / (c['n'] or 1), c['n'])
                           for b, c in sorted(per_b.items())))

    if a.out:
        json.dump({k: dict(v) for k, v in arms.items()}, open(a.out, 'w'), indent=1)
        print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
