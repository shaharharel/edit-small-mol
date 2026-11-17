#!/usr/bin/env python3
"""Export the FULL literature reasoning pool to CSV -- the pairs before the pocket requirement.

    python export_literature_pool_csv.py --out-dir ~/Downloads

WHY THIS EXISTS. `export_corpora_csv.py` exports the BUILT arms, and those are small for a reason
that is easy to mistake for a small extraction. The funnel, measured over
`data/source_papers/sarlitAB/sarlitA_pairs.json`:

    16,244  pairs extracted from 533 papers (tranche A 5,922 + B 10,322)
    11,121  is_reasoning                                  68.5% of extracted
     5,541  + both SMILES resolved                        49.8% of reasoning
     2,343  + has_pocket                                  42.3% of those  <- the BUILT corpus
       656  + CCD component identified, + leakage guards  28.0% of those  <- what TRAINED

So "sarlitA.csv has 1,027 rows" is the third line, not the first: the built arm requires a per-atom
contact table, a contact table requires a pocket, and 57.7% of resolvable reasoning pairs never
mention one. The 3,198 reasoning pairs that have both SMILES but NO pocket are not junk -- they
cannot train the pocket arm, but `sft_blind.jsonl` needs no contact table, and they are 4.9x the
656 rows anything has actually trained on.

`has_structures` IS EXACTLY "both SMILES resolved" in this pool -- 5,541 either way -- so it adds no
constraint beyond the SMILES and must not be quoted as a separate stage.

NOTHING IS FILTERED SILENTLY. Every `is_reasoning` pair is exported, including those with no SMILES
and no pocket, with `has_pocket`, `smiles_resolved` and `pocket_is_surrogate` as columns so any
subset is one filter away and the denominator is always visible. Pass --all to include the
non-reasoning pairs too.

THE SENTENCE HERE IS NOT THE TRAINING SENTENCE. `author_reason` is the labeller's paraphrase of why
the authors made the edit and `evidence_quote` is the span it came from; the built corpora's
`reference_sentence` is a further rewrite against a contact table. They are different text and a
model trained on one has not seen the other.
"""
import argparse
import collections
import csv
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..', '..'))
POOL = os.path.join(ROOT, 'data', 'source_papers', 'sarlitAB', 'sarlitA_pairs.json')

COLUMNS = [
    'pair_id', 'pmid', 'tranche', 'compound_a', 'compound_b', 'smiles_a', 'smiles_b',
    'transformation', 'author_reason', 'evidence_quote', 'reason_type', 'direction_basis',
    'has_pocket', 'pocket_is_surrogate', 'smiles_resolved', 'structural_claim',
    'pdb_id_a', 'pdb_id_b', 'structure_route_a', 'structure_route_b', 'structure_source',
    'paper_accessions', 'n_labellers', 'labellers', 'scope', 'series_id',
    'is_reactant_product', 'is_masked_warhead', 'is_warhead_control', 'n_conflicts',
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=os.path.expanduser('~/Downloads'))
    ap.add_argument('--pool', default=POOL)
    ap.add_argument('--all', action='store_true', help='include non-reasoning pairs')
    ap.add_argument('--name', default='sarlit_literature_reasoning.csv')
    a = ap.parse_args()

    x = json.load(open(a.pool))
    rows = x if isinstance(x, list) else x.get('pairs', x)
    n = len(rows)

    for i, r in enumerate(rows, 1):
        # The pool has no stable row id. A PMID plus the two compound labels is what identifies a
        # pair in the paper it came from, and is reproducible from the source; the index is a
        # tiebreak only, never a join key -- see dataset_provenance.py on serials moving.
        r['pair_id'] = '%s %s->%s' % (r.get('pmid') or 'nopmid',
                                      r.get('compound_a') or '?', r.get('compound_b') or '?')
        r['smiles_resolved'] = bool(r.get('smiles_a') and r.get('smiles_b'))
        r['n_conflicts'] = len(r.get('conflicts') or {})

    keep = rows if a.all else [r for r in rows if r.get('is_reasoning')]

    out = os.path.expanduser(a.out_dir)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, a.name)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction='ignore')
        w.writeheader()
        for r in keep:
            row = {}
            for c in COLUMNS:
                v = r.get(c)
                if isinstance(v, (list, dict)):
                    v = ' '.join(str(y) for y in v) if isinstance(v, list) else \
                        json.dumps(v, separators=(',', ':'))
                row[c] = '' if v is None else v
            w.writerow(row)

    res = [r for r in keep if r['smiles_resolved']]
    pk = [r for r in res if r.get('has_pocket')]
    print('pool: %s' % a.pool)
    print('  extracted pairs                  %6d  (%d papers, tranche %s)'
          % (n, len({r.get('pmid') for r in rows}),
             dict(collections.Counter(r.get('tranche') for r in rows))))
    print('  is_reasoning                     %6d  %.3f' % (
        sum(1 for r in rows if r.get('is_reasoning')),
        sum(1 for r in rows if r.get('is_reasoning')) / n))
    print('  exported                         %6d rows -> %s' % (len(keep), path))
    print('  of exported: SMILES resolved     %6d  %.3f' % (len(res), len(res) / len(keep)))
    print('  of exported: mentions a pocket   %6d  %.3f' % (
        sum(1 for r in keep if r.get('has_pocket')),
        sum(1 for r in keep if r.get('has_pocket')) / len(keep)))
    print('  SMILES-resolved AND pocket       %6d   <- the built arm\'s input' % len(pk))
    print('  SMILES-resolved, NO pocket       %6d   <- blind-arm headroom, untrained'
          % (len(res) - len(pk)))
    print('  reason_type: %s' % dict(collections.Counter(r.get('reason_type') for r in keep)))
    print('  n_labellers: %s' % dict(sorted(
        collections.Counter(r.get('n_labellers') for r in keep).items(), key=lambda t: str(t[0]))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
