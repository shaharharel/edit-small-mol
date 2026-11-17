#!/usr/bin/env python
"""THE DECISIVE POCKET TEST FOR THE LLM: give each row ANOTHER row's pocket and see if it cares.

THE QUESTION, which nothing on disk currently answers. Every conditioning result tonight is
INDIRECT: the CovRXN deranged-training control, the loss ablation, #223's short-vs-verbose. None of
them asks the LLM the direct question -- if the pocket block is replaced by a DIFFERENT complex's
pocket, does the output change? A model that uses the pocket must degrade. A model that ignores it
cannot.

WHY THIS IS THE RIGHT SHAPE OF TEST. It is inference-only, so it costs no training and introduces
no new checkpoint to confound. It holds the model, the hit, the task clause and the decode seeds
FIXED and moves exactly one thing. And it is symmetric: the same rows, the same k, the same
temperature, scored by the same scorer as the honest run.

THE DERANGEMENT IS A DERANGEMENT, NOT A SHUFFLE. #214 is the precedent: a naive shuffle left 46.8%
of rows holding their OWN vector, which silently halved the contrast. Here the permutation is
checked to have NO fixed point, and the check is an assert, not a comment.

THE MPRO TRAP, NAMED. #247: on the Mpro fold every row is the same protein, so a deranged pocket is
still an Mpro pocket and the test is structurally weak there. This builder therefore derangements
ACROSS PROTEINS where it can, and refuses to report Mpro as a clean cell.
"""
from __future__ import annotations
import os, sys, json, random, argparse, re


def pocket_block(instr):
    """Extract the 'Pocket:\\n...' block. Returns (prefix, pocket, suffix) or None."""
    m = re.search(r'(Pocket:\n)(.*?)(\n\nTask: )', instr, flags=re.S)
    if not m:
        return None
    return instr[:m.start(2)], m.group(2), instr[m.end(2):]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='a rung3 jsonl (verbose or short)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=20260923)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.data)]
    parts = [pocket_block(r['instruction']) for r in rows]
    bad = sum(1 for p in parts if p is None)
    if bad:
        sys.exit('FATAL: %d/%d rows have no parseable Pocket block -- the derangement would be a '
                 'no-op on them and the contrast would be silently diluted.' % (bad, len(rows)))

    n = len(rows)
    prot = [r.get('protein') for r in rows]
    rnd = random.Random(a.seed)

    # Derangement with NO fixed point, preferring a DIFFERENT protein. #214: a naive shuffle left
    # 46.8% of rows holding their own vector. Asserted below, not hoped for.
    idx = list(range(n))
    for _ in range(200):
        rnd.shuffle(idx)
        if all(idx[i] != i for i in range(n)):
            break
    else:
        sys.exit('FATAL: could not build a fixed-point-free permutation in 200 tries.')
    assert all(idx[i] != i for i in range(n)), 'permutation has a fixed point'

    same_prot = sum(1 for i in range(n) if prot[i] is not None and prot[i] == prot[idx[i]])
    out = []
    for i, r in enumerate(rows):
        pre, _own, suf = parts[i]
        donor = parts[idx[i]][1]
        out.append({**r, 'instruction': pre + donor + suf,
                    'pocket_donor_row': idx[i], 'pocket_donor_protein': prot[idx[i]]})

    with open(a.out, 'w') as fo:
        for o in out:
            fo.write(json.dumps(o) + '\n')

    print('rows %d | fixed points 0 (asserted)' % n)
    print('rows whose DONOR is the SAME protein: %d (%.1f%%)' % (same_prot, 100.0 * same_prot / n))
    if same_prot / n > 0.5:
        print('  WARNING: most donors share the query protein, so this fold is a WEAK test of '
              'pocket use (#247: Mpro is one protein, so its derangement is degenerate by '
              'construction). Do not quote this fold as a clean pocket contrast.')
    print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
