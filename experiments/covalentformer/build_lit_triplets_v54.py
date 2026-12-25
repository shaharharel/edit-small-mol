#!/usr/bin/env python
"""Join the v6+v7 resolved pairs to their episodes' rationales -> triplets the SFT builder eats.

THE PAIRS CSV HAS NO REASON IN IT, AND THAT IS BY DESIGN. lit_resolve_compounds.py answers one
question -- which two ChEMBL molecules did the author's labels "5b" and "5c" refer to -- and it
writes identity, assay and potency. The rationale lives on the episode, in the extraction
submission, because one episode can resolve to several pairs and the reason belongs to the
episode rather than to any one of them. This script is the join, and it is the only place the two
halves meet.

WHAT A ROW HAS TO CARRY. build_pocketpair_literature.py reads doc_id, label_a, label_b,
input_smiles, analogue_smiles, reason, intent_class, assay_id, std_type, delta_p,
target_chembl_id, target_name and target_type. Anything else rides along for provenance.

ORIENTATION IS TAKEN FROM THE RESOLVER, NOT RECOMPUTED. `mol_a` is the paper's first-named
compound and `delta` is signed from the same resolution, so the input/analogue assignment and the
sign of the potency change already agree with each other. Recomputing either here would be a
second opinion about the same fact, and the two would drift.

    python experiments/covalentformer/build_lit_triplets_v54.py \
        --pairs lit_v6v7_pairs.csv --submissions <episode pkg>/submissions \
        --merge-with data/lit_triplets/lit_triplets_retargeted.jsonl \
        --out data/lit_triplets/lit_triplets_v54.jsonl
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import sqlite3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--submissions', required=True,
                    help='the episode-extraction submissions directory')
    ap.add_argument('--merge-with', default='',
                    help='an existing triplets jsonl to prepend, so one file holds both rounds')
    ap.add_argument('--chembl-db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    # ---- the episodes, keyed the way the resolver names them
    reason, extra = {}, {}
    for f in glob.glob(os.path.join(os.path.expanduser(a.submissions), '*.json')):
        try:
            d = json.load(open(f))
        except ValueError:
            continue
        paper = d.get('paper') if isinstance(d, dict) else None
        doc = str(paper or os.path.basename(f).split('__')[0]).replace('doc_', '')
        for i, e in enumerate(((d.get('episodes') if isinstance(d, dict) else d) or [])):
            if not isinstance(e, dict):
                continue
            # THE KEY IS THE RESOLVER'S OWN intent_id, WHICH IT PRINTS IN FULL:
            # "doc_10059__ex1#0" -- the submission FILE stem plus the episode's index. Keying on
            # doc id and index alone silently matched nothing, because a paper can be returned by
            # more than one extractor and the stem carries which one.
            stem = os.path.basename(f)[:-5]
            key = '%s#%d' % (stem, i)
            reason[key] = (e.get('design_rationale') or '').strip()
            extra[key] = e
    print('episodes carrying a rationale: %d' % len({k for k, v in reason.items() if v}))

    rows = list(csv.DictReader(open(os.path.expanduser(a.pairs))))
    print('resolved pairs: %d' % len(rows))

    # ---- target metadata, which the SFT prompt prints as TARGET:
    tids = sorted({r['target_chembl_id'] for r in rows if r.get('target_chembl_id')})
    meta = {}
    cx = sqlite3.connect('file:%s?mode=ro' % os.path.expanduser(a.chembl_db), uri=True)
    for i in range(0, len(tids), 800):
        c = tids[i:i + 800]
        for tid, name, ttype in cx.execute(
                'SELECT chembl_id, pref_name, target_type FROM target_dictionary '
                'WHERE chembl_id IN (%s)' % ','.join('?' * len(c)), c):
            meta[tid] = (name, ttype)
    print('targets with metadata: %d of %d' % (len(meta), len(tids)))

    def f(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    out, tally = [], collections.Counter()
    for r in rows:
        doc = str(r.get('doc_id') or '').replace('doc_', '')
        key = r.get('intent_id') or ''
        why = reason.get(key) or ''
        if not why:
            tally['no rationale found for this episode -- dropped'] += 1
            continue
        if not (r.get('mol_a') and r.get('mol_b')):
            tally['missing a structure -- dropped'] += 1
            continue
        e = extra.get(key) or {}
        nm, tt = meta.get(r['target_chembl_id'], (None, None))
        out.append({
            'doc_id': int(doc) if doc.isdigit() else doc,
            'label_a': r.get('label_a'), 'label_b': r.get('label_b'),
            'input_smiles': r['mol_a'], 'analogue_smiles': r['mol_b'],
            'reason': why,
            'reason_verbatim': (e.get('reason_verbatim') or '').strip(),
            'evidence_quote': (e.get('evidence_quote') or '').strip(),
            'intent_class': e.get('intent_class') or r.get('intent_type'),
            'endpoint': e.get('endpoint'), 'outcome': e.get('outcome'),
            'target_chembl_id': r['target_chembl_id'],
            'target_name': nm, 'target_type': tt,
            'assay_id': int(r['assay_id']) if (r.get('assay_id') or '').isdigit() else None,
            'std_type': r.get('std_type'),
            'p_input': f(r.get('value_a')), 'p_analogue': f(r.get('value_b')),
            'delta_p': f(r.get('delta')),
            'mol_a_id': r.get('mol_a_id'), 'mol_b_id': r.get('mol_b_id'),
            'round': 'v6v7_v54',
        })
        tally['kept'] += 1

    merged = []
    if a.merge_with and os.path.exists(os.path.expanduser(a.merge_with)):
        for line in open(os.path.expanduser(a.merge_with)):
            d = json.loads(line)
            d.setdefault('round', 'earlier')
            merged.append(d)
        print('merging %d earlier triplets' % len(merged))
        # A pair present in both rounds keeps the EARLIER row: it is the one whose labels and
        # cofold the existing corpora were built from, and silently replacing it would change
        # rows the current M1/M2 were trained on.
        seen = {(d.get('input_smiles'), d.get('analogue_smiles'), d.get('target_chembl_id'))
                for d in merged}
        before = len(out)
        out = [d for d in out
               if (d['input_smiles'], d['analogue_smiles'], d['target_chembl_id']) not in seen]
        if before != len(out):
            print('dropped %d new rows that duplicate an earlier triplet' % (before - len(out)))

    with open(os.path.expanduser(a.out), 'w') as fh:
        for d in merged + out:
            fh.write(json.dumps(d) + '\n')
    for k, v in tally.most_common():
        print('  %-48s %6d' % (k, v))
    print('wrote %s: %d earlier + %d new = %d triplets'
          % (a.out, len(merged), len(out), len(merged) + len(out)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
