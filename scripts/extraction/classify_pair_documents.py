#!/usr/bin/env python3
"""How many of our pairs come from a PAPER, as opposed to a patent or a bulk dataset?

Motivation. We want to mine author-written SAR rationale: the medicinal chemist's own statement of
what was changed and why. That only exists in journal prose. A first pass showed 83.5% of the 1.7M
shared pairs have both molecules in one ChEMBL document and only 3,060 documents cover them, which
looked very tractable -- until the densest documents turned out to be US patents
(`US-10028961-B2`, 9,731 pairs) and PubChem BioAssay dumps. Patents carry claims and example
tables, not design reasoning, and datasets carry none at all. So the honest denominator is pairs
whose shared document is a PUBLICATION.

This script resolves every shared document's `doc_type` from the ChEMBL API, in batches, caches the
answer, and reports pairs by document type plus the publication-only paper list with DOIs.

Output: `data/pair_documents.json`  {doc_id: {doc_type, doi, pubmed_id, journal, year, title}}
        and a printed breakdown of pairs by document type.
"""
import argparse
import collections
import csv
import json
import os
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
ACT = os.path.join(ROOT, 'data', 'overlapping_assays', 'extracted', 'activities_minimal.csv')
PAIRS = os.path.join(ROOT, 'data', 'overlapping_assays', 'extracted', 'shared_pairs_deduped.csv')
OUT = os.path.join(ROOT, 'data', 'pair_documents.json')
API = 'https://www.ebi.ac.uk/chembl/api/data/document.json'
KEEP = ('doc_type', 'doi', 'pubmed_id', 'journal', 'year', 'title', 'patent_id')


def shared_documents(act, pairs):
    """-> (Counter of pairs per shared document, n_pairs, n_with_shared_doc).

    A pair counts for a document only when BOTH molecules appear in it, which is what makes the
    pair an analogue step the authors of that document actually made and could have described.
    """
    mol_doc = collections.defaultdict(set)
    with open(act) as fh:
        for r in csv.DictReader(fh):
            d = r.get('document_chembl_id')
            if d and d != 'None':
                mol_doc[r['molecule_chembl_id']].add(d)
    docs, n, got = collections.Counter(), 0, 0
    with open(pairs) as fh:
        for r in csv.DictReader(fh):
            n += 1
            sh = mol_doc.get(r['mol_a_id'], set()) & mol_doc.get(r['mol_b_id'], set())
            if sh:
                got += 1
                for d in sh:
                    docs[d] += 1
    return docs, n, got


def fetch(ids, batch, pause):
    """{doc_id: {...KEEP}} from the ChEMBL API, `batch` ids per request."""
    out = {}
    for i in range(0, len(ids), batch):
        chunk = ids[i:i + batch]
        url = '%s?%s' % (API, urllib.parse.urlencode(
            {'document_chembl_id__in': ','.join(chunk), 'limit': len(chunk)}))
        try:
            d = json.load(urllib.request.urlopen(url, timeout=60))
        except Exception as e:
            print('  batch %d failed (%s); retrying once' % (i // batch, str(e)[:60]))
            time.sleep(3.0)
            try:
                d = json.load(urllib.request.urlopen(url, timeout=60))
            except Exception as e2:
                print('  batch %d gave up: %s' % (i // batch, str(e2)[:60]))
                continue
        for r in d.get('documents', []):
            out[r['document_chembl_id']] = {k: r.get(k) for k in KEEP}
        if (i // batch) % 10 == 0:
            print('  %d/%d resolved' % (len(out), len(ids)), flush=True)
        time.sleep(pause)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--activities', default=ACT)
    ap.add_argument('--pairs', default=PAIRS)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--batch', type=int, default=20)
    ap.add_argument('--pause', type=float, default=0.1)
    a = ap.parse_args()

    docs, n, got = shared_documents(a.activities, a.pairs)
    print('pairs                      : %d' % n)
    print('pairs with a shared document: %d (%.1f%%)' % (got, 100.0 * got / n))
    print('distinct shared documents   : %d' % len(docs))

    meta = json.load(open(a.out)) if os.path.exists(a.out) else {}
    todo = [d for d in docs if d not in meta]
    print('\nresolving %d documents (%d already cached)' % (len(todo), len(meta)))
    if todo:
        meta.update(fetch(todo, a.batch, a.pause))
        json.dump(meta, open(a.out, 'w'), indent=1)
        print('wrote %s' % a.out)

    by_type = collections.Counter()
    pairs_by_type = collections.Counter()
    for d, c in docs.items():
        t = (meta.get(d) or {}).get('doc_type') or 'UNRESOLVED'
        by_type[t] += 1
        pairs_by_type[t] += c
    print('\n%-14s %8s %12s' % ('doc_type', 'docs', 'pairs'))
    for t, c in pairs_by_type.most_common():
        print('%-14s %8d %12d' % (t, by_type[t], c))

    pubs = {d: meta[d] for d in docs if (meta.get(d) or {}).get('doc_type') == 'PUBLICATION'}
    withdoi = {d: v for d, v in pubs.items() if v.get('doi')}
    print('\nPUBLICATION documents: %d, of which %d carry a DOI' % (len(pubs), len(withdoi)))
    top = sorted(pubs.items(), key=lambda kv: -docs[kv[0]])[:25]
    print('\nmost pair-dense PAPERS:')
    for d, v in top:
        print('  %-16s %5d pairs  %-11s %-5s %s' % (d, docs[d], str(v.get('journal'))[:11],
                                                    str(v.get('year')), str(v.get('doi'))))
    sidecar = a.out.replace('.json', '_papers.json')
    json.dump({d: dict(v, n_pairs=docs[d]) for d, v in pubs.items()}, open(sidecar, 'w'), indent=1)
    print('\nwrote %s' % sidecar)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
