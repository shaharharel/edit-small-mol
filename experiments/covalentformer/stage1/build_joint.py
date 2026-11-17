#!/usr/bin/env python
"""Build the JOINT single-phase corpus: rungs 1+2+3 in ONE mixture, one LoRA, one phase.

WHY THIS ARM EXISTS, AND WHY IT IS NOT A SIDESHOW. The ladder's thesis is that STAGING matters --
that rung 3 benefits from having learned rungs 1 and 2 first. The standard result in multitask
learning is the opposite: when all the data is available at once, training on the MIXTURE is a
very strong baseline, and curricula win mainly when data arrives sequentially or when a capability
cannot be acquired from the mixture at all. We have all three rungs on disk simultaneously. So
this arm is the one most likely to beat the ladder, and the ladder's claim has to survive it.

THE REWEIGHTING RULE, STATED BEFORE ANY NUMBER IS SEEN. Rung 3 is 2,626 rows against rung 1's
~759k. Two wrong ways to handle that:

  * concatenate raw       -> rung 3 is 0.3% of the mixture and is effectively never learned
  * oversample 1000x      -> 2,626 rows seen a thousand times. #121 measured that rung-3-like data
                             has NO convergence basin -- held-out loss rises monotonically after
                             epoch 0/1 in all six arms -- so this memorises by construction

The rule used instead is EXPOSURE MATCHING: repeat rung 3 exactly enough that the joint arm sees
the same number of rung-3 GRADIENT STEPS as the sequential arm's dedicated rung-3 phase. Then
joint-vs-sequential isolates WHEN rung 3 is seen, not HOW MUCH, which is the only version of the
contrast that is interpretable. --r3-repeat is derived from that, not tuned.

RUNG 1 IS SUBSAMPLED TASK-BALANCED, NOT HEAD-TRUNCATED. Dedup collapsed WARHEAD_ID 2.77x while
leaving the other three ~1.02x, so the cleaned rung-1 corpus is no longer task-balanced
(ADDUCT 225,592 / SELECTIVITY 224,481 / RETRO 225,377 / WARHEAD_ID 83,517). Taking the first N
rows would inherit that skew AND whatever ordering the builder happened to emit. Sampling equally
per task fixes both, and matters because ADDUCT is the task #248's headline lives on.

DE-LEAKING IS APPLIED TO EVERY SOURCE UNIFORMLY. #219 found rung 2 carried 108 literal eval pairs
where rung 1 had none, so a filter applied only to rung 1 would leave the joint corpus dirty via
rung 2. Any row whose input OR output canonicalises to a rung-3 EVAL analogue is dropped, matched
stereo-insensitively (#203: a 1.00% stereo leak is invisible to exact-string matching). Rung-3
TRAIN rows are of course kept -- they are the supervision.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

EVAL_FOLDS = ('test', 'valid', 'mpro')
EVAL_VARIANTS = ('R3_COV', 'R3_COVPOCK', 'R3_SMILES')


def canon(smi):
    """Canonical SMILES with stereochemistry stripped, or None if RDKit cannot parse it.

    None propagates rather than falling back to the raw string: a silent fallback would let an
    unparseable row compare equal only to itself and quietly pass the leak filter."""
    if not smi or not isinstance(smi, str):
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def load_eval_analogues(ladder_dir):
    out = set()
    n = 0
    for v in EVAL_VARIANTS:
        for f in EVAL_FOLDS:
            p = os.path.join(ladder_dir, 'rung3_%s_%s.jsonl' % (v, f))
            if not os.path.exists(p):
                continue
            n += 1
            for line in open(p):
                c = canon(json.loads(line).get('analogue'))
                if c:
                    out.add(c)
    return out, n


def clean(rows, evalset, label):
    """Drop rows touching an eval analogue on either the input or the output side."""
    kept, dropped = [], 0
    for r in rows:
        ci = canon(r.get('input'))
        co = canon(r.get('output')) if isinstance(r.get('output'), str) else None
        if (ci and ci in evalset) or (co and co in evalset):
            dropped += 1
            continue
        kept.append(r)
    print('  %-10s %7d rows -> %7d kept, %d dropped as eval-analogue contact'
          % (label, len(rows), len(kept), dropped))
    return kept


def read(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ladder-dir', default='ladder_v3')
    ap.add_argument('--rung1', default='ladder_v3/rung1_1M_clean_train.jsonl')
    ap.add_argument('--rung2', default='ladder_v3/rung2_v3_train.jsonl')
    ap.add_argument('--rung3', default='ladder_v3/rung3_R3_COV_train.jsonl')
    ap.add_argument('--rung1-n', type=int, default=280000,
                    help='total rung-1 rows, split EQUALLY across its tasks')
    ap.add_argument('--rung2-n', type=int, default=90000)
    ap.add_argument('--r3-repeat', type=int, default=3,
                    help='EXPOSURE-MATCHED to the sequential arm, not tuned. See docstring.')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=20260925)
    a = ap.parse_args()

    evalset, nfiles = load_eval_analogues(a.ladder_dir)
    print('eval analogues: %d distinct (from %d files, canonical stereo-stripped)'
          % (len(evalset), nfiles))
    if not evalset:
        sys.exit('FATAL: empty eval analogue set -- refusing to call a corpus clean against nothing')

    rng = random.Random(a.seed)
    r1 = clean(read(a.rung1), evalset, 'rung1')
    r2 = clean(read(a.rung2), evalset, 'rung2')
    r3 = read(a.rung3)          # rung-3 TRAIN is the supervision; never filtered against itself
    print('  %-10s %7d rows (supervision, not filtered)' % ('rung3', len(r3)))
    if not r1 or not r3:
        sys.exit('FATAL: rung1 or rung3 empty -- check --rung1 / --rung3 paths')

    # rung 1: equal draw per task, so dedup's WARHEAD_ID collapse does not skew the mixture
    bytask = collections.defaultdict(list)
    for r in r1:
        bytask[r.get('task', '?')].append(r)
    per = max(1, a.rung1_n // max(len(bytask), 1))
    r1s = []
    for t in sorted(bytask):
        pool = bytask[t]
        rng.shuffle(pool)
        take = pool[:per]
        r1s.extend(take)
        print('  rung1 task %-12s available %7d -> taking %6d' % (t, len(pool), len(take)))
    rng.shuffle(r2)
    r2s = r2[:a.rung2_n]
    r3s = r3 * a.r3_repeat

    for r in r1s:
        r['rung'] = 1
    for r in r2s:
        r['rung'] = 2
    for r in r3s:
        r['rung'] = 3

    mix = r1s + r2s + r3s
    rng.shuffle(mix)

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w') as fh:
        for r in mix:
            fh.write(json.dumps(r) + '\n')

    eff = 32                                        # bs 8 x accum 4
    print('\nJOINT MIX -> %s' % a.out)
    print('  rung1 %7d (%.1f%%)  rung2 %7d (%.1f%%)  rung3 %6d (%.1f%%, %d unique x%d)'
          % (len(r1s), 100.0 * len(r1s) / len(mix), len(r2s), 100.0 * len(r2s) / len(mix),
             len(r3s), 100.0 * len(r3s) / len(mix), len(r3), a.r3_repeat))
    print('  TOTAL %d rows -> %d optimizer steps at effective batch %d'
          % (len(mix), len(mix) // eff, eff))
    print('  rung-3 gradient steps: %d  (sequential arm at 3 epochs gives %d -- exposure matched)'
          % (len(r3s) // eff, len(r3) * 3 // eff))
    print('  at the MEASURED 2.39 s/step this is %.1f h' % (len(mix) / eff * 2.39 / 3600.0))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
