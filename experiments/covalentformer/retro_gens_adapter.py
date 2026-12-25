#!/usr/bin/env python
"""Regroup flat per-sample generations into the nested form score_retrospective_series.py expects.

WHY THIS EXISTS. score_retrospective_series.py was written for sample_programmes.py, which emits
ONE row per prompt carrying all k samples under a `generations` key. gen_from_prompts.py -- the
generator every arm in this programme actually uses -- emits one FLAT row per sample. Fed the flat
file, the scorer reads `r.get('generations', [])`, finds nothing, and reports "192 prompts, 0
generations" with every recovery rung at 0.0%: a table of zeros that looks like a decisive negative
result and is actually an empty join. That is the third join failure of this kind in this
programme, so this adapter exists rather than a quiet edit to the scorer.

    python experiments/covalentformer/retro_gens_adapter.py --in gens_retro_X.jsonl --out nested.jsonl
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
    a = ap.parse_args()

    by = collections.OrderedDict()
    n = 0
    for line in open(os.path.expanduser(a.src)):
        g = json.loads(line)
        pair = g.get('pair')
        if not pair:
            continue
        n += 1
        if pair not in by:
            by[pair] = {'pair': pair, 'generations': []}
        by[pair]['generations'].append(
            {'gen_smiles': g.get('gen_smiles'),
             'completion': g.get('completion'),
             'decode': 'sample_%s' % g.get('sample_idx', 0)})
    with open(os.path.expanduser(a.dst), 'w') as fh:
        for v in by.values():
            fh.write(json.dumps(v) + '\n')
    k = (float(n) / len(by)) if by else 0.0
    print('%d flat samples -> %d prompts (%.1f samples each)' % (n, len(by), k))
    print('wrote %s' % a.dst)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
