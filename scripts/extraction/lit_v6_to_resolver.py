#!/usr/bin/env python
"""Convert v6 external-round submissions into the shape `lit_resolve_compounds.py` already reads.

The v6 records name compounds by the PAPER'S OWN LABEL ('4' -> '1'), never by structure: of
22,214 before/after values sampled, 22,212 are labels. That is deliberate -- the contract asks
the extractor for the label, because ChEMBL's curators already read the paper and recorded every
molecule under that same label in `compound_records.compound_key`. So the structures and the
potencies are not missing, they are one join away, and the resolver does that join.

Two things stop the resolver reading v6 directly, and both are shape, not substance:

  * the pairs live under `pair_changes: [{before, after, ...}]`; the resolver's explicit-pairs
    branch reads `pairs: [[a, b], ...]`.
  * `paper` is our own content hash ('doc_0b5b3320'), not ChEMBL's numeric doc_id. The resolver
    strips a 'doc_' prefix and expects the number, so a hash silently produces an empty label
    index and the paper is skipped -- a zero, not an error. The DOI is the bridge.

DOI MATCHING HAS TO BE LOOSE. A strict lower/trim match on the DOI string resolves 3,211 of
3,279 papers; the 68 that miss are all Elsevier S-DOIs whose parentheses were dropped somewhere
upstream ('10.1016/s0960-894x0100030-0' for '...x(01)00030-0'). Comparing on alphanumerics only
takes it to 3,278 of 3,279, which is the whole corpus bar one.

    python scripts/extraction/lit_v6_to_resolver.py \
        --pkg ~/Downloads/covalentformer_labelling_task/lit_v6_3k \
        --out data/lit_extract/v6_intents
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path


def norm_doi(s):
    return re.sub(r'[^a-z0-9]', '', (s or '').lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', required=True, help='the labelling package (tasks/ + submissions/)')
    ap.add_argument('--out', required=True, help='directory for the resolver-shaped files')
    ap.add_argument('--chembl-db', default='data/chembl_db/chembl/36/chembl_36.db')
    a = ap.parse_args()

    pkg = Path(a.pkg).expanduser()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    cx = sqlite3.connect(a.chembl_db)
    doi2doc = {}
    for doc_id, doi in cx.execute('SELECT doc_id, doi FROM docs WHERE doi IS NOT NULL'):
        doi2doc.setdefault(norm_doi(doi), doc_id)

    # paper hash -> ChEMBL doc_id, via the task file's DOI
    hash2doc = {}
    for f in sorted((pkg / 'tasks').glob('*.json')):
        try:
            t = json.loads(f.read_text())
        except ValueError:
            continue
        doc = doi2doc.get(norm_doi(t.get('doi')))
        if doc:
            hash2doc[str(t.get('paper'))] = doc

    st = Counter()
    for f in sorted((pkg / 'submissions').glob('*.json')):
        try:
            d = json.loads(f.read_text())
        except ValueError:
            st['unparseable'] += 1
            continue
        doc = hash2doc.get(str(d.get('paper')))
        if not doc:
            st['no_chembl_doc'] += 1
            continue
        eps = []
        for e in d.get('episodes') or []:
            prs = []
            for p in e.get('pair_changes') or []:
                b, c = str(p.get('before') or '').strip(), str(p.get('after') or '').strip()
                if b and c:
                    prs.append([b, c])
            if not prs:
                st['episode_without_pair'] += 1
                continue
            eps.append({
                'pairs': prs,
                # carried through so a resolved pair can be traced to the rationale that
                # licensed it; the resolver copies what it recognises and ignores the rest.
                'purpose': e.get('design_rationale'),
                'reason_verbatim': e.get('reason_verbatim'),
                'intent_type': e.get('intent_class'),
                'basis': e.get('basis'),
                'outcome': e.get('outcome'),
            })
            st['pairs_in'] += len(prs)
        if not eps:
            st['paper_without_episode'] += 1
            continue
        (out / ('doc_%s.json' % doc)).write_text(json.dumps(
            {'paper': str(doc), 'episodes': eps}, indent=1))
        st['papers_written'] += 1

    print('papers in package : %d' % len(list((pkg / 'submissions').glob('*.json'))))
    print('hash->ChEMBL doc  : %d of %d tasks' % (len(hash2doc),
                                                  len(list((pkg / 'tasks').glob('*.json')))))
    for k, v in st.most_common():
        print('  %-22s %d' % (k, v))
    return 0


if __name__ == '__main__':
    sys.exit(main())
