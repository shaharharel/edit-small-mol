#!/usr/bin/env python
"""Give a PocketPair-literature corpus the `verdict` / excluded-row structure the loader requires.

`load_rows_jsonl` (v6/sft_data.py) asserts that a corpus carries its own rejects: rows with split
'excluded', verdict 'REJECT' and an empty completion. That invariant is what makes it impossible
for a rejected pair to reach training by accident, so it is satisfied here rather than patched out.

The build scripts drop excluded triplets silently. They are recorded here instead -- the pairs
whose target is not a single protein, and the pairs with no cofold of that molecule against that
target. Both are real exclusions from the same extraction, so the file ends up stating its own
coverage instead of hiding it.

    python experiments/covalentformer/add_lit_excluded_rows.py --dir data/pocketpair_lit_v2
"""
from __future__ import annotations

import argparse
import collections
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='data/pocketpair_lit_v2')
    ap.add_argument('--files', nargs='*',
                    default=['sft_pocket_9k.jsonl', 'sft_pocket_5k_potency.jsonl'])
    ap.add_argument('--triplets', default='data/lit_triplets/lit_triplets_retargeted.jsonl')
    ap.add_argument('--arm', default='pocket')
    a = ap.parse_args()

    built = {}
    for name in a.files:
        p = os.path.join(ROOT, a.dir, name)
        if not os.path.exists(p):
            print('skip (absent): %s' % p)
            continue
        built[name] = [json.loads(l) for l in open(p)]
    if not built:
        return 1

    # the union of what any file in this corpus kept -- a pair excluded from the 5k because it is
    # potency-flat is NOT a reject, it is simply out of that file's scope, so it must not be
    # written back in as one.
    kept_anywhere = {r['pair'] for rows in built.values() for r in rows}

    trip = [json.loads(l) for l in open(os.path.join(ROOT, a.triplets))]
    excluded, seen = [], set()
    for r in trip:
        pid = '%s::%s->%s' % (r['doc_id'], r['label_a'], r['label_b'])
        if pid in kept_anywhere or pid in seen:
            continue
        seen.add(pid)
        why = ('target is not a single protein' if r.get('target_type') != 'SINGLE PROTEIN'
               else 'no cofold of this molecule against this target')
        excluded.append({
            'pair': pid, 'task_id': pid, 'doc_id': r['doc_id'],
            'target_chembl_id': r.get('target_chembl_id'), 'target': r.get('target_name'),
            'target_type': r.get('target_type'),
            'input_smiles': r['input_smiles'], 'analogue_smiles': r['analogue_smiles'],
            'sentence': '', 'completion': '', 'prompt': '',
            'arm': a.arm, 'split': 'excluded', 'verdict': 'REJECT', 'verdict_reason': why,
            'intent_class': r.get('intent_class'), 'source': 'lit_v53',
        })
    print('excluded rows available: %d' % len(excluded))
    print('  %s' % dict(collections.Counter(e['verdict_reason'] for e in excluded)))

    for name, rows in built.items():
        for r in rows:
            r.setdefault('verdict', 'ACCEPT')
            r.setdefault('verdict_reason', '')
            r.setdefault('arm', a.arm)
        keep = {r['pair'] for r in rows}
        out = rows + [e for e in excluded if e['pair'] not in keep]
        p = os.path.join(ROOT, a.dir, name)
        with open(p, 'w') as fh:
            for r in out:
                fh.write(json.dumps(r) + '\n')
        c = collections.Counter(r['split'] for r in out)
        print('%-28s total %6d | train %5d val %4d excluded %5d'
              % (name, len(out), c['train'], c['val'], c['excluded']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
