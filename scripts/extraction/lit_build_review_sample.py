#!/usr/bin/env python
"""Build a cross-paper review packet: does each retrieved pair really show that edit?

Counts cannot answer this. We know 59/106 directional SMARTS retrieve something and that
the median |delta| is 0.456 log, and neither fact says the molecules differ by the
transformation the author described. A pattern can be right in isolation and still select
the wrong pairs -- it can match a second copy of the group elsewhere in the molecule, or
sit inside a scaffold that also changed.

So each sampled intent is shipped with its verbatim quote, its SMARTS, and up to
`--pairs-per-intent` retrieved pairs as SMILES, and a reviewer answers per PAIR whether the
difference between the two molecules is the stated edit.

Sampling is STRATIFIED ACROSS PAPERS -- at most `--per-paper` intents from any one paper.
Drawing 45 rows at random would have taken most of them from the two or three papers that
retrieved thousands of pairs, and told us about those papers rather than the method.

Usage:
  python scripts/extraction/lit_build_review_sample.py --n 45 \
      --out data/lit_extract/review_sample.json
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default='data/lit_extract/intent_pairs.csv')
    ap.add_argument('--intents', default='data/lit_extract/intents')
    ap.add_argument('--n', type=int, default=45)
    ap.add_argument('--per-paper', type=int, default=5)
    ap.add_argument('--pairs-per-intent', type=int, default=3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    by_intent = defaultdict(list)
    with open(a.pairs) as f:
        for r in csv.DictReader(f):
            by_intent[(r['doc_file'], r['intent_id'])].append(r)

    # intent records, for the quote and the SMARTS the reviewer has to judge against
    recs = {}
    for p in Path(a.intents).glob('*.json'):
        d = json.loads(p.read_text())
        for it in d.get('intents', []):
            recs[(p.name, it['intent_id'])] = it

    rnd = random.Random(a.seed)
    keys = sorted(by_intent)
    rnd.shuffle(keys)

    picked, per_paper = [], defaultdict(int)
    for k in keys:
        if per_paper[k[0]] >= a.per_paper:
            continue
        it = recs.get(k)
        if not it:
            continue
        prs = by_intent[k]
        # spread the pairs over the delta range rather than taking the first three, which
        # are whatever order the retrieval happened to emit
        prs = sorted(prs, key=lambda r: abs(float(r['delta'])))
        step = max(1, len(prs) // a.pairs_per_intent)
        sel = prs[::step][:a.pairs_per_intent]
        tr = it.get('transformation') or {}
        picked.append({
            'review_id': f'r{len(picked) + 1:03d}',
            'paper': k[0],
            'intent_id': k[1],
            'quote': it.get('quote'),
            'purpose': it.get('purpose'),
            'intent_type': it.get('intent_type'),
            'pocket_related': it.get('pocket_related'),
            'residues_verbatim': it.get('residues_verbatim') or [],
            'transformation_from': tr.get('from'),
            'transformation_to': tr.get('to'),
            'smarts_from': tr.get('smarts_from'),
            'smarts_to': tr.get('smarts_to'),
            'n_pairs_retrieved_total': len(prs),
            'pairs': [{
                'pair_id': f"{p['mol_a_id']}__{p['mol_b_id']}",
                'assay_id': p['assay_id'],
                'std_type': p['std_type'],
                'mol_a': p['mol_a'], 'mol_b': p['mol_b'],
                'value_a_nM': p['value_a'], 'value_b_nM': p['value_b'],
                'delta_log': p['delta'], 'tanimoto': p['tanimoto'],
            } for p in sel],
        })
        per_paper[k[0]] += 1
        if len(picked) >= a.n:
            break

    Path(a.out).write_text(json.dumps(picked, indent=1))
    print(f'{len(picked)} intents from {len(per_paper)} papers, '
          f'{sum(len(x["pairs"]) for x in picked)} pairs to judge')
    for p, n in sorted(per_paper.items()):
        print(f'   {p:26} {n}')
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
