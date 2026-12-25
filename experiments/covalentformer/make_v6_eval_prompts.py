#!/usr/bin/env python
"""Turn the held-out half of a built v6 corpus into an eval prompt file.

THIS FILE IS THE POINT OF THE WHOLE EXERCISE. `lit_common_eval_P2.jsonl` -- the benchmark every
arm has been scored on -- has 33 of its 34 papers inside M1v2fix's training set, with 64.4% of its
exact (input, analogue) pairs and 83.7% of its reference rationales. So no arm has ever been
measured out of distribution, and the 89.2% change-match headline is an in-distribution number.

The v6 split reserves 150 papers before any arm is built; of those, 56 survive the single-protein
and cofold filters, giving ~1,176 prompts. That is 5.8x the old benchmark's 202 prompts and,
unlike it, genuinely held out. Both the v6 arms AND the v5.3 control are scored on this one file,
which is the only way the data-version comparison means anything.

Schema mirrors lit_common_eval_P2.jsonl field for field so score_lit_eval.py and
score_block_uptake.py read it unchanged.

    python experiments/covalentformer/make_v6_eval_prompts.py \
        --corpus data/v6_corpus_delta/sft_pocket_9k.jsonl --out data/v6_eval/v6_heldout_eval.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import re

RES = re.compile(r'\b([A-Z]{3})(\d+)\b')


def residues(prompt):
    """-> (residues named in the per-atom table, residues only in the closest-approach block).

    score_block_uptake.py measures whether a rationale cites a residue the per-atom table never
    shows, which is the only evidence that the residue BLOCK is doing work the table cannot.
    """
    table, block = prompt, ''
    if 'POCKET RESIDUES WITHIN' in prompt:
        table, block = prompt.split('POCKET RESIDUES WITHIN', 1)
    t = {m.group(0) for m in RES.finditer(table)}
    b = {m.group(0) for m in RES.finditer(block)}
    return sorted(t), sorted(b - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', default='val')
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    n = 0
    with open(a.out, 'w') as fh:
        for line in open(a.corpus):
            r = json.loads(line)
            if r.get('split') != a.split:
                continue
            p = r.get('prompt') or ''
            # the reference rationale is the completion minus its SMILES line
            comp = r.get('completion') or ''
            reason = comp.split('SMILES:')[0].strip()
            tr, br = residues(p)
            fh.write(json.dumps({
                'eval_id': '%04d' % n,
                'task_id': r.get('task_id') or r.get('pair'),
                'doc_id': r.get('doc_id'),
                'prompt': p,
                'target': r.get('target'),
                'target_chembl_id': r.get('target_chembl_id'),
                'input_smiles': r.get('input_smiles'),
                'ref_analogue_smiles': r.get('analogue_smiles'),
                'ref_reason': reason,
                'intent_class': r.get('intent_class'),
                'potency_gain_log': r.get('potency_gain_log'),
                'in_5k': False,
                'arm': r.get('arm') or 'pocket',
                'table_residues': tr,
                'block_only_residues': br,
                'pocket_repr': 'table+block5A',
            }) + '\n')
            n += 1
    docs = {json.loads(l)['doc_id'] for l in open(a.out)}
    print('wrote %s: %d prompts over %d held-out papers' % (a.out, n, len(docs)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
