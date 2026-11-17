#!/usr/bin/env python
"""The one evaluation set all PocketPair arms are scored on.

WHY A COMMON SET AND NOT EACH RUN'S OWN VAL LOSS. The two literature corpora have different
irreducible loss floors: 66.9% of the 9k's rows share a prompt AND a reason with another row that
has a different answer, against 53.9% of the 5k's, so the best possible cross-entropy differs
between them by roughly 0.57 nats before a single weight is trained. Comparing chemdfm_lit9k's
val loss with chemdfm_lit5k's would therefore rank the corpora by how degenerate they are. Every
arm has to answer the same questions, and the answers have to be scored on the molecule produced,
not on the probability assigned to one of several acceptable ones.

THE POOL. 34 papers are held out of BOTH training sets (checked: zero of the 9k's val papers
appear in the 5k's train split and vice versa). That is all the clean data there is -- every other
paper with a cofolded pocket is in the 9k's training half -- so this set is 424 rows at most, and
one paper is 11-14% of it. That is a real limit on the precision of any difference measured here
and it is stated rather than hidden.

TWO CAPS, both to stop degeneracy from deciding the score:
  --max-per-prompt 2   one input molecule contributing 44 rows would otherwise dominate.
  --max-per-paper 20   one paper contributing 100 rows would make the set a study of that paper.

    python experiments/covalentformer/build_lit_common_eval.py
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
    ap.add_argument('--dir', default='data/pocketpair_lit')
    ap.add_argument('--out', default='data/pocketpair_lit/lit_common_eval.jsonl')
    ap.add_argument('--max-per-prompt', dest='max_per_prompt', type=int, default=2)
    ap.add_argument('--max-per-paper', dest='max_per_paper', type=int, default=20)
    ap.add_argument('--seed', type=int, default=20261116)
    a = ap.parse_args()

    import random
    rng = random.Random(a.seed)
    load = lambda f: [json.loads(l) for l in open(os.path.join(ROOT, a.dir, f))]
    keep = lambda rs: [r for r in rs
                       if r.get('verdict') != 'REJECT' and r.get('split') in ('train', 'val')]
    nine, five = keep(load('sft_pocket_9k.jsonl')), keep(load('sft_pocket_5k_potency.jsonl'))

    tr = {r['doc_id'] for r in nine if r['split'] == 'train'} | \
         {r['doc_id'] for r in five if r['split'] == 'train'}
    pool = [r for r in nine if r['doc_id'] not in tr]
    print('papers in either training split: %d' % len(tr))
    print('candidate rows on papers held out of both: %d over %d papers'
          % (len(pool), len({r['doc_id'] for r in pool})))

    rng.shuffle(pool)
    per_prompt, per_paper, out = collections.Counter(), collections.Counter(), []
    for r in pool:
        if per_prompt[r['prompt']] >= a.max_per_prompt:
            continue
        if per_paper[r['doc_id']] >= a.max_per_paper:
            continue
        per_prompt[r['prompt']] += 1
        per_paper[r['doc_id']] += 1
        out.append(r)

    # THE PROMPT IS THE TRAINING PROMPT UNCHANGED. A model is asked at eval exactly what it was
    # asked at train; any rewording here would measure prompt sensitivity instead of the corpus.
    rows = [{'eval_id': '%04d' % i, 'task_id': r['task_id'], 'doc_id': r['doc_id'],
             'prompt': r['prompt'], 'target': r['target'],
             'target_chembl_id': r['target_chembl_id'],
             'input_smiles': r['input_smiles'],
             'ref_analogue_smiles': r['analogue_smiles'], 'ref_reason': r['sentence'],
             'intent_class': r.get('intent_class'),
             'potency_gain_log': r.get('potency_gain_log'),
             'in_5k': (r.get('potency_gain_log') or 0) > 0, 'arm': 'pocket'}
            for i, r in enumerate(sorted(out, key=lambda x: x['task_id']))]
    path = os.path.join(ROOT, a.out)
    with open(path, 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')
    gains = sum(1 for r in rows if r['in_5k'])
    print('\nwrote %d rows over %d papers, %d targets -> %s'
          % (len(rows), len({r['doc_id'] for r in rows}),
             len({r['target_chembl_id'] for r in rows}), path))
    print('  potency-improving %d (%.0f%%) | the 5k arm never saw a non-improving pair, so this '
          'split is reported separately' % (gains, 100.0 * gains / max(1, len(rows))))
    top = collections.Counter(r['doc_id'] for r in rows).most_common(3)
    print('  largest paper contributes %d rows (%.0f%% of the set)'
          % (top[0][1], 100.0 * top[0][1] / max(1, len(rows))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
