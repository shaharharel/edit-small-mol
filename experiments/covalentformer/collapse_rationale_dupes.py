#!/usr/bin/env python
"""Collapse an author's analogue series to one row, keeping the analogue that worked best.

THIS IS THE LOSSY CONTROL, not the proposed fix. The literature corpus attaches one extracted
design episode to every pair in the author's series: 6,674 training rows carry 2,391 distinct
rationales, mean multiplicity 7.73, max 60. Collapsing each (prompt, rationale) group to a single
row equalises the text gradient -- and throws away two thirds of the molecule supervision with it,
since the discarded rows are the only place the answer distribution is represented. The intended
treatment is `train_sft.py --reason-weight inv_k`, which equalises the text gradient and keeps all
the molecules. This script exists so that treatment has something to be measured against.

WHICH ANALOGUE SURVIVES. The most potent one, by `potency_gain_log`. For a hit-to-lead model that
is the chemically right choice -- the series exists because the chemist was climbing, and the row
we keep should be the top of the climb rather than an arbitrary member. Ties and missing deltas
fall back to the group's MEDOID by Morgan similarity, so the kept molecule is the one most typical
of what the rationale actually produced rather than whichever row the file happened to list first.

The excluded/REJECT rows are passed through untouched: `v6/sft_data.py:load_rows_jsonl` asserts
that the excluded split is exactly the rejects with empty completions, and a build that drops them
dies ten seconds into training.

    python experiments/covalentformer/collapse_rationale_dupes.py \
        --in data/pocketpair_lit/sft_pocket_9k.jsonl \
        --out data/pocketpair_lit/sft_pocket_9k_collapsed.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out', dest='dst', required=True)
    ap.add_argument('--splits', nargs='+', default=['train'],
                    help='which splits to collapse. TRAIN ONLY by default, deliberately: '
                         'collapsing the validation half as well shrinks it from 424 rows to 185 '
                         'and the arm stops being comparable with every other arm it is supposed '
                         'to be measured against. The intervention is a TRAINING intervention; '
                         'the yardstick must not move with it.')
    a = ap.parse_args()

    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fpc = {}

    def fp(s):
        if s not in fpc:
            m = Chem.MolFromSmiles(s or '')
            fpc[s] = gen.GetFingerprint(m) if m else None
        return fpc[s]

    def medoid(rows):
        fs = [(r, fp(r.get('analogue_smiles'))) for r in rows]
        fs = [(r, f) for r, f in fs if f is not None]
        if len(fs) < 2:
            return rows[0]
        best, bs = fs[0][0], -1.0
        for r, f in fs:
            s = sum(DataStructs.TanimotoSimilarity(f, g) for _, g in fs if g is not f)
            if s > bs:
                best, bs = r, s
        return best

    rows = [json.loads(l) for l in open(a.src)]
    keep, other = [], []
    groups = collections.defaultdict(list)
    for r in rows:
        if r.get('split') in a.splits:
            groups[(r.get('split'), r['prompt'], r.get('sentence') or '')].append(r)
        else:
            other.append(r)

    tally = collections.Counter()
    for (split, _, _), g in groups.items():
        if len(g) == 1:
            tally['%s: rationale used once' % split] += 1
            keep.append(g[0])
            continue
        pot = [r for r in g if r.get('potency_gain_log') is not None]
        if pot:
            top = max(pot, key=lambda r: r['potency_gain_log'])
            ties = [r for r in pot if r['potency_gain_log'] == top['potency_gain_log']]
            pick = top if len(ties) == 1 else medoid(ties)
            tally['%s: kept the most potent analogue' % split] += 1
        else:
            pick = medoid(g)
            tally['%s: no potency, kept the medoid' % split] += 1
        tally['%s: rows dropped' % split] += len(g) - 1
        keep.append(pick)

    out = keep + other
    with open(a.dst, 'w') as fh:
        for r in out:
            fh.write(json.dumps(r) + '\n')
    for k, v in sorted(tally.items()):
        print('  %-44s %6d' % (k, v))
    for sp in ('train', 'val'):  # val must be IDENTICAL unless it was explicitly collapsed
        b = sum(1 for r in rows if r.get('split') == sp)
        c = sum(1 for r in out if r.get('split') == sp)
        print('%-6s %5d -> %5d rows (-%.0f%%)' % (sp, b, c, 100 * (1 - c / max(1, b))))
    print('excluded/REJECT rows passed through: %d' % len(other))
    print('wrote %s' % a.dst)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
