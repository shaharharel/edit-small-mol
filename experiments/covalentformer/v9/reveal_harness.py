#!/usr/bin/env python3
"""Enforced progressive disclosure for leakage validation.

DEFECT D38: validators were handed the raw TASK.json, so reading it exposed every reasoning level
at once; two disclosed that they had seen later levels before committing a level-1 answer. That
compromises exactly the row the experiment exists to measure. Exhortation cannot fix this -- the
data file itself is the leak -- so disclosure is enforced structurally here: a level is served only
after an answer to the previous one is on disk, and committed answers are append-only.

Usage, by a validator:
    reveal_harness.py --task data/v9_joint/TASK.json --validator V1 --record J003 next
        -> prints the parent structure and ONLY the levels released so far
    reveal_harness.py ... --record J003 commit --classification informative_open \
        --proposal "..." --confidence 4 --why "..."
        -> records the answer and releases the next level

`next` refuses to advance while the current level is uncommitted, so the ordering cannot be
skipped by reading ahead; the file the validator can see never contains an unreleased level.
"""
from __future__ import annotations
import argparse, json, os, sys, datetime

LEVELS = ['objective', 'hypothesis', 'strategy', 'constraints']
CLASSES = ['goal_conditioned', 'strategy_conditioned', 'product_revealing',
           'informative_open', 'too_vague']

def state_path(task, validator):
    return os.path.join(os.path.dirname(task), 'reveal_state_%s.json' % validator)

def load_state(p):
    return json.load(open(p)) if os.path.exists(p) else {}

def save_state(p, s):
    tmp = p + '.tmp'
    json.dump(s, open(tmp, 'w'), indent=1)
    os.replace(tmp, p)

def get_record(task, rid):
    t = json.load(open(task))
    for r in t['records']:
        if r['record_id'] == rid: return r
    sys.exit('no such record: %s' % rid)

def released(rec, st):
    """Levels this validator has earned the right to see: the first, plus one per commit."""
    present = [L for L in LEVELS if L in (rec.get('levels') or {})]
    n = len(st.get('commits', []))
    return present[:n + 1], present

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True)
    ap.add_argument('--validator', required=True)
    ap.add_argument('--record', required=True)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('next')
    c = sub.add_parser('commit')
    c.add_argument('--classification', required=True, choices=CLASSES)
    c.add_argument('--proposal', required=True)
    c.add_argument('--confidence', type=float, required=True)
    c.add_argument('--why', required=True)
    sub.add_parser('status')
    a = ap.parse_args()

    rec = get_record(a.task, a.record)
    sp = state_path(a.task, a.validator)
    all_state = load_state(sp)
    st = all_state.setdefault(a.record, {'commits': []})

    rel, present = released(rec, st)

    if a.cmd == 'status':
        print(json.dumps({'record': a.record, 'levels_present': present,
                          'levels_released': rel, 'commits': len(st['commits']),
                          'complete': len(st['commits']) >= len(present)}, indent=1))
        return 0

    if a.cmd == 'commit':
        if len(st['commits']) >= len(present):
            sys.exit('all %d levels of %s are already committed' % (len(present), a.record))
        st['commits'].append({'level_index': len(st['commits']),
                              'level_revealed': rel[-1],
                              'cumulative_levels': list(rel),
                              'classification': a.classification,
                              'proposal': a.proposal, 'confidence': a.confidence, 'why': a.why,
                              'at': datetime.datetime.now().isoformat(timespec='seconds')})
        save_state(sp, all_state)
        rel2, _ = released(rec, st)
        print('committed level %d (%s). ' % (len(st['commits']), rel[-1]), end='')
        if len(st['commits']) >= len(present):
            print('RECORD COMPLETE - no further levels.')
        else:
            print('next level released: %s' % rel2[-1])
        return 0

    # next: show the parent and ONLY released levels
    if len(st['commits']) >= len(present):
        print(json.dumps({'record': a.record, 'status': 'complete',
                          'message': 'all levels committed; nothing further to reveal'}, indent=1))
        return 0
    view = {'record_id': rec['record_id'], 'parent_label': rec.get('parent_label'),
            'parent_smiles': rec.get('parent_smiles'),
            'level_now_revealed': rel[-1], 'level_number': len(rel),
            'levels_visible': {L: rec['levels'][L] for L in rel},
            'levels_remaining_count': len(present) - len(rel),
            'instruction': 'Commit a proposal, confidence and classification for THIS level before '
                           'the next is released. You cannot see later levels until you do.'}
    print(json.dumps(view, indent=2))
    return 0

if __name__ == '__main__':
    sys.exit(main())
