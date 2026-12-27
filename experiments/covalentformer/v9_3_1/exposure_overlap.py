#!/usr/bin/env python3
"""Measure reference exposure of an evaluation panel against a training population.

THE THREE CLAIMS, which this tool keeps apart and never collapses:

  VERIFIED CHECKPOINT MEMBERSHIP   the checkpoint's own training pair list says so.
                                   NOT measurable for mol2mol: the prior ships no pair
                                   list, only `origina_data_source: "ChEMBL 28"`, which is
                                   the checkpoint attesting its corpus.
  PUBLISHED-CORPUS OVERLAP         the reference appears in the published training corpus.
                                   This is what this tool measures when given that corpus.
  RECONSTRUCTED ELIGIBILITY        the reference COULD have been built by the documented
                                   pipeline. Weakest, and never evidence of inclusion.

WHY THE CATEGORIES STAY SEPARATE. "Exposed" collapses six different facts. A reference whose
exact directed pair is in training is a different claim from one that merely shares a molecule,
and a per-query rate is a different quantity from a per-reference rate when a query carries
anything from 1 to 54 references.

THE CONTROLS ARE NOT OPTIONAL, because every cell here can return a clean, well-formed zero
from a defect instead of from the data:
  - unparseable SMILES fall to `neither` and manufacture an absence
  - an unresolved parent makes four of the six cells UNABLE to fire
  - a join that cannot match anything returns zero for the right-looking reason
So: parents must resolve or the run REFUSES; parse counts are printed beside the categories;
and a self-join positive control proves the matcher can fire before any zero is believed.
"""
import argparse
import json
import os
import sys

from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

CATEGORIES = ('exact_directed', 'reverse_pair', 'both_molecules', 'parent_only',
              'product_only', 'neither')


def canon(s, stereo=True):
    if not s:
        return None
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    if not stereo:
        Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def load_panel(scoring_path, inputs_path):
    """Returns {query_id: {'parent':smi,'refs':[smi],'paper_id':x}}.

    Two panel shapes exist and they differ in WHERE THE PARENT LIVES: E2Dev carries it in the
    scoring file, E1Dev only in the inputs file, whose rows are nested as
    {'inputs': {...}, 'join_keys': {'query_id': ...}}. Reading E1Dev with E2Dev's assumption
    yields parent=None on every query, which silently empties four of six categories.
    """
    sc = json.load(open(scoring_path))
    parents = {}
    if inputs_path and os.path.exists(inputs_path):
        inp = json.load(open(inputs_path))
        rows = inp if isinstance(inp, list) else (inp.get('queries') or inp.get('rows') or inp)
        it = rows if isinstance(rows, list) else [dict(v, query_id=k) for k, v in rows.items()]
        for r in it:
            body = r.get('inputs', r)
            qid = (r.get('join_keys') or {}).get('query_id') or r.get('query_id')
            if qid and body.get('parent_smiles'):
                parents[qid] = body['parent_smiles']
    out = {}
    for qid, row in sc.items():
        out[qid] = {'parent': row.get('parent_smiles') or parents.get(qid),
                    'refs': list(row.get('direct') or []),
                    'paper_id': row.get('paper_id')}
    return out


def load_training(path, parent_key='parent_smiles', product_key='product', stereo=True):
    pairs, mols, papers = set(), set(), set()
    n = 0
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            n += 1
            p, q = canon(r.get(parent_key), stereo), canon(r.get(product_key), stereo)
            if p:
                mols.add(p)
            if q:
                mols.add(q)
            if p and q:
                pairs.add((p, q))
            if r.get('paper_id'):
                papers.add(r['paper_id'])
    return {'pairs': pairs, 'mols': mols, 'papers': papers, 'n_records': n}


def classify(parent, ref, tr):
    if parent and ref and (parent, ref) in tr['pairs']:
        return 'exact_directed'
    if parent and ref and (ref, parent) in tr['pairs']:
        return 'reverse_pair'
    in_p, in_r = parent in tr['mols'], ref in tr['mols']
    if in_p and in_r:
        return 'both_molecules'
    if in_p:
        return 'parent_only'
    if in_r:
        return 'product_only'
    return 'neither'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--scoring', required=True)
    ap.add_argument('--inputs', default=None, help='needed for panels that keep the parent here')
    ap.add_argument('--training', required=True, help='JSONL with parent/product per row')
    ap.add_argument('--parent-key', default='parent_smiles')
    ap.add_argument('--product-key', default='product')
    ap.add_argument('--no-stereo', action='store_true', help='sensitivity run, never the primary')
    ap.add_argument('--label', default='panel')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    stereo = not a.no_stereo

    panel = load_panel(a.scoring, a.inputs)
    tr = load_training(a.training, a.parent_key, a.product_key, stereo)

    # ---- CONTROLS, before any number is believed -----------------------------------------
    n_q = len(panel)
    parents_ok = sum(1 for v in panel.values() if canon(v['parent'], stereo))
    if parents_ok < n_q:
        print(f"[REFUSED] parent resolved for only {parents_ok} of {n_q} queries. Four of the "
              f"six categories cannot fire without a parent, so the result would be a zero "
              f"manufactured by the instrument. Supply --inputs for this panel.", file=sys.stderr)
        return 4
    self_hits = 0
    probe = list(tr['pairs'])[:200]
    for p, q in probe:
        if classify(p, q, tr) == 'exact_directed':
            self_hits += 1
    if probe and self_hits != len(probe):
        print(f"[REFUSED] self-join control failed: {self_hits}/{len(probe)} training pairs "
              f"do not match themselves, so a zero here would say nothing.", file=sys.stderr)
        return 4

    cats = {k: 0 for k in CATEGORIES}
    per_query = {}
    n_ref = n_bad = 0
    for qid, v in panel.items():
        par = canon(v['parent'], stereo)
        qcats = {k: 0 for k in CATEGORIES}
        for rs in v['refs']:
            pr = canon(rs, stereo)
            n_ref += 1
            if pr is None:
                n_bad += 1
                continue
            c = classify(par, pr, tr)
            cats[c] += 1
            qcats[c] += 1
        per_query[qid] = qcats
    any_exposed = sum(1 for q in per_query.values()
                      if sum(q[k] for k in CATEGORIES if k != 'neither') > 0)
    exact_q = sum(1 for q in per_query.values() if q['exact_directed'] > 0)
    paper_hits = sum(1 for v in panel.values() if v['paper_id'] in tr['papers'])

    rep = {'label': a.label, 'stereo': stereo, 'n_queries': n_q,
           'n_references': n_ref, 'references_unparseable': n_bad,
           'training_records': tr['n_records'], 'training_pairs': len(tr['pairs']),
           'training_molecules': len(tr['mols']), 'training_papers': len(tr['papers']),
           'controls': {'parents_resolved': f'{parents_ok}/{n_q}',
                        'self_join': f'{self_hits}/{len(probe)}'},
           'per_reference': cats,
           'per_query': {'any_exposure': any_exposed, 'exact_directed': exact_q,
                         'paper_in_training': paper_hits, 'denominator': n_q},
           'claim_level': 'published_corpus_overlap -- NOT verified checkpoint membership'}
    print(json.dumps(rep, indent=1, sort_keys=True))
    if a.out:
        json.dump(rep, open(a.out, 'w'), indent=1, sort_keys=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
