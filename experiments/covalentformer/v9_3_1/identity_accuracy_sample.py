#!/usr/bin/env python3
"""Draw the 40-pair structure-identity accuracy sample and SEAL the mapped structures.

Blind-first is the whole protocol: the reconstruction must be written from the publication before
the pipeline's mapping is seen. So this script writes TWO files --

  WORKSHEET  paper, episode, pair, the two labels, the change description and the table ref.
             No structure. This is what the reconstruction is done against.
  SEALED     the same rows with the ChEMBL-resolved SMILES for each endpoint. Opened only after
             every reconstruction is recorded.

20 pairs per arm, drawn uniformly at random without replacement from the EXISTING audit samples
(arm v9.3.1: data/v9_3_1_prod50/audit200_external/auditors/a*/in/records.json, 200 unique pairs;
arm v9.3: data/v9_3_1_prod50/auditB/scorer_{X,Y}.json, 240 unique records, all arm B per
auditB/KEY_DO_NOT_SHIP.json). Seed fixed so the draw is reproducible and was not reshuffled.

With --delivered the draw is made instead from the HISTORICAL v9.3 blinded audit packets
(data/v9_3_audit200/auditors/*/in/records.json, 200 unique pairs / 57 papers), and SEALED carries
the SMILES THOSE PACKETS ACTUALLY SHIPPED rather than a fresh ChEMBL lookup. That is the stronger
artefact to measure: it is the delivered structure, not a reproduction of it. (The two agree on
400/400 endpoints -- see identity_mapper_equivalence.py.)

READS ONLY apart from its two outputs.
"""
from __future__ import annotations
import argparse, collections, glob, json, os, random, re, sqlite3

SEED = 20261220


def doc_num(x):
    m = re.match(r'^doc[_-]?(\d+)$', str(x or '').strip(), re.I)
    return m.group(1) if m else str(x or '').strip()


def chembl_labels(db, docs):
    cx = sqlite3.connect('file:%s?mode=ro' % db, uri=True)
    out = {}
    for d in docs:
        m = collections.defaultdict(list)
        for k, s in cx.execute(
                'select cr.compound_key, cs.canonical_smiles from compound_records cr '
                'left join compound_structures cs on cs.molregno=cr.molregno '
                'where cr.doc_id=? and cr.compound_key is not null', (int(d),)):
            if s:
                m[str(k)].append(s)
        out[d] = {k: sorted(set(v)) for k, v in m.items()}
    cx.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', required=True)
    ap.add_argument('--worksheet', required=True)
    ap.add_argument('--sealed', required=True)
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--delivered', action='store_true',
                    help='draw from the v9.3 audit packets and seal their SHIPPED SMILES')
    a = ap.parse_args()

    if a.delivered:
        pool = {}
        for f in sorted(glob.glob('data/v9_3_audit200/auditors/*/in/records.json')):
            for r in json.load(open(f)):
                pool.setdefault(r['pair_uid'], r)
        rng = random.Random(SEED)
        ws, sealed = [], []
        for r in [pool[k] for k in rng.sample(sorted(pool), a.n)]:
            row = {'arm': 'v9.3_delivered', 'id': r['pair_uid'], 'paper_id': r['paper_id'],
                   'doc_id': doc_num(r['paper_id']), 'doi': r.get('doi'),
                   'title': (r.get('title') or '')[:160],
                   'before_label': r.get('parent_label'), 'after_label': r.get('product_label'),
                   'change_description': r.get('strategy_text', ''),
                   'table_ref': r.get('pair_evidence', ''),
                   'change_quote': (r.get('change_quote') or '')[:400]}
            ws.append(row)
            sealed.append(dict(row, before_mapped=r.get('parent_smiles') or None,
                               after_mapped=r.get('product_smiles') or None,
                               before_n_structs=1 if r.get('parent_smiles') else 0,
                               after_n_structs=1 if r.get('product_smiles') else 0))
        json.dump({'seed': SEED, 'source': 'v9_3_audit200 delivered packets', 'rows': ws},
                  open(a.worksheet, 'w'), indent=1)
        json.dump({'seed': SEED, 'source': 'v9_3_audit200 delivered packets', 'rows': sealed},
                  open(a.sealed, 'w'), indent=1)
        print('worksheet %d rows -> %s' % (len(ws), a.worksheet))
        print('sealed    %d rows -> %s  (DO NOT OPEN BEFORE RECONSTRUCTION)' % (len(sealed), a.sealed))
        print('papers    %d' % len({x['doc_id'] for x in ws}))
        return

    poolA = {}
    for f in sorted(glob.glob('data/v9_3_1_prod50/audit200_external/auditors/a*/in/records.json')):
        for r in json.load(open(f)):
            poolA.setdefault(r['pair_uid'], r)
    key = json.load(open('data/v9_3_1_prod50/auditB/KEY_DO_NOT_SHIP.json'))
    poolB = {}
    for s in ('X', 'Y'):
        for r in json.load(open('data/v9_3_1_prod50/auditB/scorer_%s.json' % s)):
            poolB.setdefault(r['record_id'], r)
    poolB = {k: v for k, v in poolB.items() if key.get(k, '').split('|')[0] == 'B'}

    rng = random.Random(SEED)
    pick = {'v9.3.1': [poolA[k] for k in rng.sample(sorted(poolA), a.n)],
            'v9.3': [poolB[k] for k in rng.sample(sorted(poolB), a.n)]}

    docs = sorted({doc_num(r['paper_id']) for rs in pick.values() for r in rs})
    labs = chembl_labels(a.db, docs)

    ws, sealed = [], []
    for armn, rs in pick.items():
        for r in rs:
            d = doc_num(r['paper_id'])
            row = {'arm': armn, 'id': r.get('pair_uid') or r.get('record_id'),
                   'paper_id': r['paper_id'], 'doc_id': d,
                   'before_label': r.get('before'), 'after_label': r.get('after'),
                   'change_description': r.get('change_description', ''),
                   'table_ref': r.get('table_ref', ''),
                   'change_quote': (r.get('change_quote') or '')[:400]}
            ws.append(row)
            sealed.append(dict(row,
                               before_mapped=(labs[d].get(str(r.get('before'))) or [None])[0],
                               after_mapped=(labs[d].get(str(r.get('after'))) or [None])[0],
                               before_n_structs=len(labs[d].get(str(r.get('before'))) or []),
                               after_n_structs=len(labs[d].get(str(r.get('after'))) or [])))
    json.dump({'seed': SEED, 'rows': ws}, open(a.worksheet, 'w'), indent=1)
    json.dump({'seed': SEED, 'rows': sealed}, open(a.sealed, 'w'), indent=1)
    print('worksheet %d rows -> %s' % (len(ws), a.worksheet))
    print('sealed    %d rows -> %s  (DO NOT OPEN BEFORE RECONSTRUCTION)' % (len(sealed), a.sealed))
    print('papers    %d' % len(docs))


if __name__ == '__main__':
    main()
