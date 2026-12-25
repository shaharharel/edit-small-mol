#!/usr/bin/env python3
"""Harvest just the citing PubMed id of every PDB entry, flushing as it goes.

WHY THIS EXISTS SEPARATELY. The full metadata sweep (`build_v2_candidate_papers.py`) collects
ligand ids, UniProt targets and deposition dates as well, which is what ranks the candidates -- but
it only writes its cache at the end, so nothing downstream can start until it finishes. That was a
design mistake: acquisition is the long pole and it only needs the paper identifiers.

So this is the minimal version: one field per entry, written to disk every few batches. It can run
alongside the full sweep, and the paper list it produces is enough to start fetching full text
immediately. Ranking can be applied later, when the richer sweep lands.

The query is deliberately small -- a PubMed id, a DOI and the journal -- so batches are several
times faster than the full one.
"""
import argparse
import collections
import json
import os
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PAPERS = os.path.join(ROOT, 'data', 'source_papers')
GRAPHQL = 'https://data.rcsb.org/graphql'
UA = 'edit-small-mol/1.0 (mailto:shaharh@quris.ai)'
GQL = """query($ids:[String!]!){ entries(entry_ids:$ids){
  rcsb_id
  rcsb_primary_citation { pdbx_database_id_PubMed pdbx_database_id_DOI journal_abbrev year }
} }"""


def post(payload, timeout=90, tries=3):
    data = json.dumps(payload).encode()
    for k in range(tries):
        try:
            req = urllib.request.Request(
                GRAPHQL, data=data,
                headers={'User-Agent': UA, 'Content-Type': 'application/json'})
            return json.load(urllib.request.urlopen(req, timeout=timeout))
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(1.2 * (k + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', default=os.path.join(PAPERS, 'v2_entry_ids.json'))
    ap.add_argument('--out', default=os.path.join(PAPERS, 'v2_entry_pmids.json'))
    ap.add_argument('--batch', type=int, default=150)
    ap.add_argument('--pause', type=float, default=0.03)
    ap.add_argument('--flush-every', type=int, default=10, help='batches between disk writes')
    ap.add_argument('--reverse', action='store_true',
                    help='walk the id list backwards, so two passes meet in the middle')
    a = ap.parse_args()

    ids = json.load(open(a.ids))
    if a.reverse:
        ids = ids[::-1]
    store = json.load(open(a.out)) if os.path.exists(a.out) else {}
    todo = [i for i in ids if i not in store]
    print('entries: %d total, %d already harvested, %d to do' % (len(ids), len(store), len(todo)))

    nb = 0
    try:
        for k in range(0, len(todo), a.batch):
            chunk = todo[k:k + a.batch]
            try:
                d = post({'query': GQL, 'variables': {'ids': chunk}})
            except Exception as e:
                print('  batch at %d failed: %s' % (k, str(e)[:50]), flush=True)
                continue
            for e in (d.get('data', {}).get('entries') or []):
                c = e.get('rcsb_primary_citation') or {}
                store[e['rcsb_id']] = {
                    'pmid': str(c.get('pdbx_database_id_PubMed') or '') or None,
                    'doi': c.get('pdbx_database_id_DOI'),
                    'journal': c.get('journal_abbrev'), 'year': c.get('year')}
            nb += 1
            if nb % a.flush_every == 0:
                json.dump(store, open(a.out, 'w'))
                done = len(store)
                pm = len({v['pmid'] for v in store.values() if v.get('pmid')})
                print('  %d entries harvested, %d distinct papers' % (done, pm), flush=True)
            time.sleep(a.pause)
    finally:
        json.dump(store, open(a.out, 'w'))

    papers = collections.defaultdict(list)
    for pdb, v in store.items():
        if v.get('pmid'):
            papers[v['pmid']].append(pdb)
    mined = set(json.load(open(os.path.join(PAPERS, 'expected_pairs.json'))))
    multi = {p: e for p, e in papers.items() if len(e) >= 2}
    print('\nentries harvested      %7d' % len(store))
    print('distinct papers        %7d' % len(papers))
    print('  with >=2 entries     %7d' % len(multi))
    print('  not in version A     %7d' % len([p for p in papers if p not in mined]))
    out_list = os.path.splitext(a.out)[0] + '_papers.txt'
    fresh = sorted((p for p in papers if p not in mined),
                   key=lambda p: -len(papers[p]))
    open(out_list, 'w').write('\n'.join(fresh) + '\n')
    print('wrote %s  (%d pmids, most-deposited first)' % (out_list, len(fresh)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
