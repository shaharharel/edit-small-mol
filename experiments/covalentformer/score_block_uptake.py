#!/usr/bin/env python
"""Does the model actually READ the 5 A residue block, or just score better with it present?

THE TEST. The 4 A contact table names one protein atom per ligand atom -- about 10.6 residues on
the common eval. The block names every residue within 5 A -- about 20.3. The difference, 9.7
residues a prompt, is 48% of the pocket and is reachable from NOWHERE ELSE in the prompt. So:

    a residue the model names is in the TABLE        both arms could have read it
    ... in BLOCK-ONLY                                only a P2 prompt contains it
    ... in NEITHER                                   the prompt does not support it at all

If P2 names block-only residues at the same rate as P1, the block is decoration and its loss
advantage comes from something else. If P2 moves mentions out of NEITHER and into BLOCK-ONLY, it
is reading the block and its extra grounding is real. Either way the question stops being about
nats.

THREE RUNS MAKE THE CLAIM, not one:
    P1 on the P1 prompt form      the baseline rate of naming a block-only residue by knowledge,
                                  inference from the table, or luck
    P2 on the P2 prompt form      the same rate when the block is actually present
    P2 on the P1 prompt form      the ablation: the same model with its block removed. If its
                                  block-only rate collapses to P1's, the uptake is causal.

AND THE SWAP IS THE NULL. In the swapped eval the block lists ANOTHER protein's residues. A model
reading the block will name those; a model reciting target knowledge from pretraining will not.
Naming a swapped block's residues is not a failure here -- it is the positive control that proves
the channel is being read at all.

    python experiments/covalentformer/score_block_uptake.py \
        --gens gens_pocket21k_P2.jsonl --eval data/pocketpair_lit/lit_common_eval_P2.jsonl \
        --tag P2_on_P2
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re

AA3 = ('Ala Arg Asn Asp Cys Gln Glu Gly His Ile Leu Lys Met Phe Pro Ser Thr Trp Tyr Val').split()
MENTION = re.compile(r'\b(%s)[\s\-]?(\d{1,4})\b' % '|'.join(AA3 + [a.upper() for a in AA3]), re.I)


def named(text):
    """{'TYR129', ...} as the model wrote them, upper-cased three-letter + number."""
    return {'%s%s' % (m.group(1).upper(), m.group(2)) for m in MENTION.finditer(text or '')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', required=True)
    ap.add_argument('--eval', dest='ev', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    ev = {}
    for l in open(a.ev):
        r = json.loads(l)
        ev[r.get('eval_id') or r.get('task_id')] = r
    gens = [json.loads(l) for l in open(a.gens)]
    print('%s: %d generations, %d eval rows' % (a.tag, len(gens), len(ev)))

    tally = collections.Counter()
    per_row = []
    for g in gens:
        key = g.get('eval_id') or g.get('task_id')
        e = ev.get(key)
        if not e:
            tally['generation has no matching eval row'] += 1
            continue
        txt = g.get('generation') or g.get('completion') or g.get('text') or ''
        reason = txt.split('SMILES:')[0]
        tbl = {s.upper() for s in e.get('table_residues') or []}
        blk = {s.upper() for s in e.get('block_only_residues') or []}
        n = named(reason)
        in_t = n & tbl
        in_b = n & blk
        other = n - tbl - blk
        tally['rows'] += 1
        tally['rows naming >=1 residue'] += bool(n)
        tally['rows naming >=1 BLOCK-ONLY residue'] += bool(in_b)
        tally['mentions'] += len(n)
        tally['mentions in the 4A table'] += len(in_t)
        tally['mentions BLOCK-ONLY'] += len(in_b)
        tally['mentions supported by neither'] += len(other)
        per_row.append({'id': key, 'named': sorted(n), 'block_only': sorted(in_b),
                        'table': sorted(in_t), 'unsupported': sorted(other)})

    n_rows = max(1, tally['rows'])
    n_men = max(1, tally['mentions'])
    print('\nrows                                   %5d' % tally['rows'])
    print('rows naming a residue                  %5d  %5.1f%%'
          % (tally['rows naming >=1 residue'], 100.0 * tally['rows naming >=1 residue'] / n_rows))
    print('rows naming a BLOCK-ONLY residue       %5d  %5.1f%%   <- the uptake number'
          % (tally['rows naming >=1 BLOCK-ONLY residue'],
             100.0 * tally['rows naming >=1 BLOCK-ONLY residue'] / n_rows))
    print('\nresidue mentions                       %5d' % tally['mentions'])
    for k, lab in (('mentions in the 4A table', 'in the 4 A table (either arm could)'),
                   ('mentions BLOCK-ONLY', 'BLOCK-ONLY (P2 prompt only)'),
                   ('mentions supported by neither', 'supported by neither')):
        print('  %-38s %5d  %5.1f%%' % (lab, tally[k], 100.0 * tally[k] / n_men))
    grounded = tally['mentions in the 4A table'] + tally['mentions BLOCK-ONLY']
    print('\ngrounded in the prompt somewhere:      %5d  %5.1f%%'
          % (grounded, 100.0 * grounded / n_men))

    if a.out:
        rec = {'tag': a.tag, 'gens': a.gens, 'eval': a.ev, 'counts': dict(tally)}
        all_ = {}
        if os.path.exists(a.out):
            all_ = json.load(open(a.out))
        all_[a.tag] = rec
        json.dump(all_, open(a.out, 'w'), indent=1)
        print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
