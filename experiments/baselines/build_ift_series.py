"""Convert our literature held-out papers into incremental-CLM SAR series.

WHAT THEIR METHOD IS. Incremental fine-tuning (Hoermann/Merk, Nat Commun 2026) takes ONE SAR
series, sorts it by potency, splits it into `boxes`, and fine-tunes a pretrained chemical language
model on progressively more potent boxes. The model is never told a target or a pocket -- the bias
toward potent chemistry comes only from the order of the training data. Then it samples molecules.

WHY IT IS THE FAIREST OF THE EIGHT BASELINES FOR US. It is the only one whose task is ours:
given what a programme has made so far, propose the next, more potent analogue. No fragment to
complete, no growth vector to supply, no anchor atom to choose -- which is exactly what stalled
Delete and Diffleop. So a loss here is a real loss and we should run it honestly.

THE COMPARISON, stated so it cannot be quietly tilted:
  * Their model sees the SERIES with potencies and NO pocket.
  * Ours sees ONE molecule with a pocket contact table and NO potencies.
  Neither is a subset of the other, so this is a system comparison, not an ablation. The shared
  question is the only one that matters to a chemist: do the proposed molecules turn out to be the
  analogues the authors actually made?

HOW THE SERIES ARE BUILT. Per paper: every compound appearing on either side of an extracted
design pair, with a potency in that paper's assay, deduplicated by canonical SMILES. Values are
converted to pActivity (-log10 M) because that is what their pipeline expects, and their own
`--splitting values` then holds out the most potent box. We do NOT hold out by hand: using their
splitter means the held-out set is chosen by their rules, not ours.

MINIMUM SERIES SIZE. Their published series run 42-79 compounds; our median paper has 17. Papers
below --min-series are written out but flagged, because a 6-compound series is not a fair test of
a method designed to ride a potency trajectory, and reporting it as one would understate them.
"""
import argparse
import collections
import csv
import json
import math
import os

from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')


def canon(s):
    m = Chem.MolFromSmiles((s or '').strip())
    return Chem.MolToSmiles(m) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', default='data/v6_eval/v6_heldout_eval.jsonl')
    ap.add_argument('--pairs', default='data/lit_extract/v6_pairs_resolved.csv')
    ap.add_argument('--out-dir', default='data/baselines/ift_series')
    ap.add_argument('--min-series', type=int, default=20)
    a = ap.parse_args()

    ev = [json.loads(l) for l in open(a.eval)]
    docs = {r['doc_id'] for r in ev}
    # the analogues the authors actually made, per paper -- the recovery target. Collected from the
    # eval set itself so it matches the metric our own arms are scored on, row for row.
    made = collections.defaultdict(set)
    for r in ev:
        c = canon(r.get('ref_analogue_smiles'))
        if c:
            made[r['doc_id']].add(c)

    per = collections.defaultdict(dict)
    assay = {}
    for x in csv.DictReader(open(a.pairs)):
        d = x.get('doc_id')
        if d not in docs:
            continue
        st = (x.get('std_type') or 'IC50').strip() or 'IC50'
        for sm, val in ((x.get('mol_a'), x.get('value_a')), (x.get('mol_b'), x.get('value_b'))):
            c = canon(sm)
            if not c or not val:
                continue
            try:
                v = float(val)
            except ValueError:
                continue
            if v <= 0:
                continue
            # nM -> pActivity. Keeping the MOST potent measurement when a compound is reported
            # twice: their splitter orders on this value, so a stale duplicate would misplace the
            # compound in the trajectory.
            p = -math.log10(v * 1e-9)
            if c not in per[d] or p > per[d][c]:
                per[d][c] = p
            assay[d] = st

    os.makedirs(a.out_dir, exist_ok=True)
    rows, manifest = [], []
    for d, cmpds in sorted(per.items()):
        n = len(cmpds)
        ident = 'DOC: %s' % d
        for c, p in sorted(cmpds.items(), key=lambda kv: kv[1]):
            rows.append({'identifier': ident, 'smiles': c, 'value': '%.6f' % p,
                         'type': assay.get(d, 'IC50'),
                         'description': 'literature design series, doc %s' % d,
                         'assay_type': 'B'})
        manifest.append({'doc_id': d, 'identifier': ident, 'n_compounds': n,
                         'n_made_by_authors': len(made.get(d, ())),
                         'fair_test': n >= a.min_series})

    p = os.path.join(a.out_dir, 'prepared.csv')
    with open(p, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['identifier', 'smiles', 'value', 'type',
                                          'description', 'assay_type'])
        w.writeheader()
        w.writerows(rows)
    json.dump(manifest, open(os.path.join(a.out_dir, 'manifest.json'), 'w'), indent=1)
    json.dump({d: sorted(v) for d, v in made.items()},
              open(os.path.join(a.out_dir, 'authors_made.json'), 'w'), indent=1)

    fair = [m for m in manifest if m['fair_test']]
    print('%d papers, %d compound-rows -> %s' % (len(manifest), len(rows), p))
    print('FAIR TEST (>= %d compounds): %d papers, %d compounds'
          % (a.min_series, len(fair), sum(m['n_compounds'] for m in fair)))
    print('too small to be a fair test of their method: %d papers'
          % (len(manifest) - len(fair)))
    print('recovery targets written: %d papers' % len(made))


if __name__ == '__main__':
    main()
