#!/usr/bin/env python3
"""Cut a joint arm down to ONE training row per distinct context, keeping validation whole.

WHAT THIS IS FOR. The v8 joint and R arms have 4,491 distinct prompts behind 14,719 rows: a
medicinal chemist works a hit by making many analogues of one parent, so identical conditioning
(target, input ligand, pocket table) appears with ~5.6 different right answers. This arm removes
that fan-out by brute force -- one row per context -- so the training curve can be read with the
one-to-many structure absent and compared against the arm that has it.

TWO THINGS THAT WOULD MAKE THE COMPARISON MEANINGLESS IF GOT WRONG, both handled here.

  VALIDATION IS NOT TOUCHED. Every val row survives, fan-out included. The point of the run is to
  compare eval curves, and eval loss computed over a different set of rows is a different number.
  Dedup is applied to the TRAIN split only.

  THE EPOCH AXIS STOPS BEING COMPARABLE. ~4.4k rows is ~550 optimizer steps per epoch against the
  full arm's 1,788, so "epoch 1" here is a third of the data of "epoch 1" there. Curves from this
  arm must be plotted against OPTIMIZER STEPS or tokens seen, never epochs, and the run needs
  roughly 6.5 epochs to reach the step count the full arm reaches in 2. If the two curves overlay
  once drawn against steps, the fan-out was never the thing -- which is itself the result.

WHICH ROW SURVIVES is a seeded uniform choice among the context's rows, not the first: the rows
arrive grouped by paper and in corpus-build order, so taking the head would systematically prefer
whichever analogue the extraction happened to emit first, and that correlates with position in the
paper's table. `--prefer` can take the longest or shortest rationale instead, to check that the
result does not depend on the choice.

Usage:
  python make_unique_context_arm.py --in v8arms/sft_out_v8allf --out v8arms/sft_out_v8uniq
"""
import argparse
import collections
import json
import os
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True, help='corpus dir holding sft_pocket.jsonl')
    ap.add_argument('--out', dest='dst', required=True)
    ap.add_argument('--arm', default='pocket')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--prefer', default='random', choices=['random', 'longest', 'shortest'],
                    help='which row of a context survives; random is the default and the one to '
                         'report, the others exist to show the answer is not an artifact of it')
    a = ap.parse_args()

    src = os.path.join(a.src, 'sft_%s.jsonl' % a.arm)
    rows = [json.loads(l) for l in open(src) if l.strip()]
    rng = random.Random(a.seed)

    by_split = collections.Counter(r.get('split') for r in rows)
    groups = collections.OrderedDict()
    keep, other = [], []
    for r in rows:
        if r.get('split') != 'train':
            other.append(r)          # val and the excluded REJECT rows pass through untouched
            continue
        groups.setdefault(r['prompt'], []).append(r)

    for _, g in groups.items():
        if len(g) == 1 or a.prefer == 'random':
            keep.append(g[rng.randrange(len(g))] if len(g) > 1 else g[0])
        elif a.prefer == 'longest':
            keep.append(max(g, key=lambda r: len(r.get('sentence') or '')))
        else:
            keep.append(min(g, key=lambda r: len(r.get('sentence') or '')))

    sizes = sorted(len(g) for g in groups.values())
    n_tr = sum(1 for r in rows if r.get('split') == 'train')
    os.makedirs(a.dst, exist_ok=True)
    out = os.path.join(a.dst, 'sft_%s.jsonl' % a.arm)
    # Written in the original file order so a diff against the source stays readable, and so the
    # shuffler -- not this script -- decides the order the trainer sees.
    order = {id(r): i for i, r in enumerate(rows)}
    with open(out, 'w') as fh:
        for r in sorted(keep + other, key=lambda r: order[id(r)]):
            fh.write(json.dumps(r) + '\n')

    val = sum(1 for r in other if r.get('split') == 'val')
    print('source %s: %d rows (%s)' % (src, len(rows), dict(by_split)))
    print('train contexts %d, rows %d -> %d kept (%.1f%% dropped), prefer=%s seed=%d'
          % (len(groups), n_tr, len(keep), 100.0 * (n_tr - len(keep)) / max(1, n_tr),
             a.prefer, a.seed))
    print('context group sizes: median %d, p90 %d, max %d'
          % (sizes[len(sizes) // 2], sizes[int(0.9 * (len(sizes) - 1))], sizes[-1]))
    print('val rows kept whole: %d' % val)
    print('steps per epoch at effective batch 8: %d (full arm: %d)'
          % (len(keep) // 8, n_tr // 8))
    print('   -> plot against OPTIMIZER STEPS, not epochs; ~%.1f epochs here equal 1 full-arm epoch'
          % (n_tr / max(1, len(keep))))
    print('wrote %s' % out)


if __name__ == '__main__':
    main()
