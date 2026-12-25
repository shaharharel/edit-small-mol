#!/usr/bin/env python3
"""Version B: every PDB paper that could contain an analogue pair, not just the ones our MMP
filter happened to keep.

WHY THERE IS A VERSION B. The 1,069 papers behind version A were derived from `sft_pocket.jsonl`,
an already-filtered training set, so they inherit all of its constraints: both compounds in the
same paper, same target, a Tanimoto floor, heavy-atom delta bounds. Those exist to make clean MMP
rows and they are the right filters for that job. They are the wrong filters for mining prose,
because the thing we now extract -- the chemists' stated reason -- does not require the two
molecules to be similar, to share a paper, or to both have been deposited:

  * a scaffold hop described at length fails a Tanimoto cut but carries the best rationale
  * a series spanning three publications is one design story that the same-paper rule cuts apart
  * a paper that deposited ONE structure yields zero MMP pairs by construction, yet can describe a
    dozen analogue steps in prose

So the candidate set here is defined by what a paper can plausibly contain, not by what survived a
pair extractor: a protein structure, a drug-like ligand, and at least two distinct such ligands
somewhere in the paper's own depositions.

HOW. Three stages, each cached so the run is resumable:
  1. enumerate every PDB entry with a protein and a ligand in a drug-like mass window;
  2. fetch, per entry, its primary citation, its UniProt targets and its ligand ids;
  3. group by citation, keep papers with >= MIN_LIGANDS distinct ligands, drop the papers version A
     already used, and rank by how many distinct ligands the paper deposited -- the best available
     proxy for how much SAR its text will carry.

WHAT THIS DOES NOT DO. It does not decide whether a paper is med-chem. A fragment screen, an
enzyme-mechanism study and a crystallography validation set all pass these filters and all yielded
nothing when read. Version A's extractors skipped ~10% of papers wholesale for exactly this reason,
and in a set selected only for "two ligands" that fraction will be much higher. The output is a
candidate list to be sampled and measured, not a work order.
"""
import argparse
import collections
import json
import os
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PAPERS = os.path.join(ROOT, 'data', 'source_papers')
SEARCH = 'https://search.rcsb.org/rcsbsearch/v2/query'
GRAPHQL = 'https://data.rcsb.org/graphql'
UA = 'edit-small-mol/1.0 (mailto:shaharh@quris.ai)'
# ligands that are solvents, buffers, cryoprotectants or crystallisation additives: present in
# thousands of entries and never the subject of an SAR campaign
JUNK_LIGANDS = {
    'HOH', 'GOL', 'EDO', 'PEG', 'PGE', 'PG4', 'P6G', '1PE', '2PE', 'MPD', 'DMS', 'TRS', 'EPE',
    'MES', 'ACT', 'ACY', 'FMT', 'CIT', 'FLC', 'TLA', 'MLA', 'SIN', 'IPA', 'MOH', 'EOH', 'ACN',
    'SO4', 'PO4', 'NO3', 'CL', 'BR', 'IOD', 'NA', 'K', 'MG', 'CA', 'ZN', 'MN', 'FE', 'FE2', 'CU',
    'NI', 'CO', 'CD', 'HG', 'AU', 'PT', 'SR', 'BA', 'CS', 'RB', 'LI', 'AL', 'F', 'OXY', 'PER',
    'NH4', 'AZI', 'CN', 'SCN', 'BME', 'DTT', 'DTU', 'TCE', 'IMD', 'BTB', 'BCT', 'CO3', 'SAM',
    'SAH', 'ATP', 'ADP', 'AMP', 'GTP', 'GDP', 'GMP', 'NAD', 'NAP', 'NDP', 'FAD', 'FMN', 'COA',
    'HEM', 'HEC', 'CLA', 'BCL', 'PLP', 'TPP', 'B12', 'BTN', 'UDP', 'UTP', 'CTP', 'TTP', 'NAG',
    'NDG', 'BGC', 'GLC', 'MAN', 'BMA', 'FUC', 'GAL', 'SIA', 'XYP', 'SUC', 'TRE', 'MYR', 'PLM',
    'OLA', 'STE', 'LMT', 'LDA', 'BOG', 'C8E', 'DDQ', 'HTG', 'OCT', 'D10', 'D12', 'UNL', 'UNX',
}


def post(url, payload, timeout=120, tries=4):
    data = json.dumps(payload).encode()
    for k in range(tries):
        try:
            req = urllib.request.Request(
                url, data=data, headers={'User-Agent': UA, 'Content-Type': 'application/json'})
            return json.load(urllib.request.urlopen(req, timeout=timeout))
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(1.5 * (k + 1))


def enumerate_entries(mw_min, mw_max, cache_path):
    """Every entry id with a protein and a non-polymer component in the mass window."""
    if os.path.exists(cache_path):
        ids = json.load(open(cache_path))
        print('entry ids from cache: %d' % len(ids))
        return ids
    q = {
        'query': {'type': 'group', 'logical_operator': 'and', 'nodes': [
            {'type': 'terminal', 'service': 'text_chem',
             'parameters': {'attribute': 'chem_comp.formula_weight', 'operator': 'range',
                            'value': {'from': mw_min, 'to': mw_max}}},
            {'type': 'terminal', 'service': 'text',
             'parameters': {'attribute': 'rcsb_entry_info.polymer_entity_count_protein',
                            'operator': 'greater', 'value': 0}},
        ]},
        'return_type': 'entry',
        'request_options': {'return_all_hits': True,
                            'results_content_type': ['experimental']},
    }
    d = post(SEARCH, q, timeout=300)
    ids = [r['identifier'] for r in d.get('result_set', [])]
    print('entries with a protein and a ligand of MW %.0f-%.0f : %d' % (mw_min, mw_max, len(ids)))
    json.dump(ids, open(cache_path, 'w'))
    return ids


GQL = """query($ids:[String!]!){ entries(entry_ids:$ids){
  rcsb_id
  struct { title }
  rcsb_accession_info { deposit_date }
  rcsb_primary_citation { pdbx_database_id_PubMed pdbx_database_id_DOI journal_abbrev year title }
  polymer_entities { rcsb_polymer_entity_container_identifiers {
      reference_sequence_identifiers { database_accession database_name } } }
  nonpolymer_entities { nonpolymer_comp { chem_comp { id formula_weight } } }
} }"""


def fetch_meta(ids, store, batch, pause):
    """Fill `store` with per-entry metadata, skipping what is already there. Resumable."""
    todo = [i for i in ids if i not in store]
    print('metadata to fetch: %d of %d entries' % (len(todo), len(ids)))
    for k in range(0, len(todo), batch):
        chunk = todo[k:k + batch]
        try:
            d = post(GRAPHQL, {'query': GQL, 'variables': {'ids': chunk}})
        except Exception as e:
            print('  batch at %d failed (%s); skipping' % (k, str(e)[:50]), flush=True)
            continue
        for e in (d.get('data', {}).get('entries') or []):
            cit = e.get('rcsb_primary_citation') or {}
            ups = []
            for pe in (e.get('polymer_entities') or []):
                for r in ((pe.get('rcsb_polymer_entity_container_identifiers') or {})
                          .get('reference_sequence_identifiers') or []):
                    if (r or {}).get('database_name') == 'UniProt' and r.get('database_accession'):
                        ups.append(r['database_accession'])
            ligs = []
            for ne in (e.get('nonpolymer_entities') or []):
                cc = ((ne.get('nonpolymer_comp') or {}).get('chem_comp') or {})
                cid = cc.get('id')
                if cid and cid not in JUNK_LIGANDS and (cc.get('formula_weight') or 0) >= 200:
                    ligs.append(cid)
            store[e['rcsb_id']] = {
                'pmid': str(cit.get('pdbx_database_id_PubMed') or '') or None,
                'doi': cit.get('pdbx_database_id_DOI'),
                'journal': cit.get('journal_abbrev'), 'year': cit.get('year'),
                'title': cit.get('title'),
                'deposit': (e.get('rcsb_accession_info') or {}).get('deposit_date'),
                'uniprot': sorted(set(ups)), 'ligands': sorted(set(ligs)),
            }
        if (k // batch) % 20 == 0:
            print('  %d/%d entries' % (min(k + batch, len(todo)), len(todo)), flush=True)
        time.sleep(pause)
    return store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mw-min', type=float, default=250.0)
    ap.add_argument('--mw-max', type=float, default=750.0)
    ap.add_argument('--min-ligands', type=int, default=2,
                    help='distinct drug-like ligands a paper must have deposited')
    ap.add_argument('--batch', type=int, default=50)
    ap.add_argument('--pause', type=float, default=0.05)
    ap.add_argument('--ids-cache', default=os.path.join(PAPERS, 'v2_entry_ids.json'))
    ap.add_argument('--meta-cache', default=os.path.join(PAPERS, 'v2_entry_meta.json'))
    ap.add_argument('--out', default=os.path.join(PAPERS, 'v2_candidate_papers'))
    ap.add_argument('--limit', type=int, default=0, help='for a quick trial run')
    a = ap.parse_args()

    ids = enumerate_entries(a.mw_min, a.mw_max, a.ids_cache)
    if a.limit:
        ids = ids[:a.limit]
    store = json.load(open(a.meta_cache)) if os.path.exists(a.meta_cache) else {}
    try:
        fetch_meta(ids, store, a.batch, a.pause)
    finally:
        json.dump(store, open(a.meta_cache, 'w'))
        print('metadata cached for %d entries' % len(store))

    # what version A already used
    mined = set(json.load(open(os.path.join(PAPERS, 'expected_pairs.json'))))

    papers = collections.defaultdict(lambda: {'entries': [], 'ligands': set(), 'uniprot': set(),
                                              'first': None, 'last': None})
    no_cit = 0
    for pdb, m in store.items():
        key = m.get('pmid') or (('doi:' + m['doi']) if m.get('doi') else None)
        if not key:
            no_cit += 1
            continue
        p = papers[key]
        p['entries'].append(pdb)
        p['ligands'].update(m['ligands'])
        p['uniprot'].update(m['uniprot'])
        for f in ('journal', 'year', 'title', 'doi'):
            p.setdefault(f, m.get(f))
        d = m.get('deposit')
        if d:
            p['first'] = min(p['first'] or d, d)
            p['last'] = max(p['last'] or d, d)

    rows = []
    for key, p in papers.items():
        if len(p['ligands']) < a.min_ligands:
            continue
        pmid = key if not key.startswith('doi:') else None
        rows.append({'pmid': pmid, 'doi': p.get('doi') or (key[4:] if not pmid else None),
                     'journal': p.get('journal'), 'year': p.get('year'), 'title': p.get('title'),
                     'n_entries': len(p['entries']), 'n_ligands': len(p['ligands']),
                     'n_targets': len(p['uniprot']),
                     'first_deposit': p['first'], 'last_deposit': p['last'],
                     'already_mined': bool(pmid and pmid in mined),
                     'entries': sorted(p['entries'])[:40],
                     'ligands': sorted(p['ligands'])[:60],
                     'uniprot': sorted(p['uniprot'])[:10]})
    rows.sort(key=lambda r: (-r['n_ligands'], -r['n_entries']))
    fresh = [r for r in rows if not r['already_mined']]

    print('\n' + '=' * 70)
    print('VERSION B CANDIDATE PAPERS')
    print('=' * 70)
    print('  entries with metadata                 %7d' % len(store))
    print('  entries with no primary citation      %7d' % no_cit)
    print('  distinct citing papers                %7d' % len(papers))
    print('  with >=%d distinct drug-like ligands   %7d' % (a.min_ligands, len(rows)))
    print('  already used by version A             %7d' % (len(rows) - len(fresh)))
    print('  NEW candidate papers                  %7d' % len(fresh))
    print()
    with_pmid = [r for r in fresh if r['pmid']]
    print('  new candidates with a PubMed id       %7d   (fetchable by our pipeline)'
          % len(with_pmid))
    for thr in (2, 3, 5, 10, 20):
        n = sum(1 for r in fresh if r['n_ligands'] >= thr)
        print('    with >=%2d ligands                   %7d' % (thr, n))

    json.dump(rows, open(a.out + '.json', 'w'), indent=1)
    import csv
    with open(a.out + '.tsv', 'w', newline='') as fh:
        w = csv.writer(fh, delimiter='\t')
        w.writerow(['pmid', 'doi', 'journal', 'year', 'n_entries', 'n_ligands', 'n_targets',
                    'first_deposit', 'last_deposit', 'already_mined', 'title'])
        for r in rows:
            w.writerow([r['pmid'] or '', r['doi'] or '', (r['journal'] or '')[:30], r['year'],
                        r['n_entries'], r['n_ligands'], r['n_targets'], r['first_deposit'] or '',
                        r['last_deposit'] or '', 'Y' if r['already_mined'] else '',
                        (r['title'] or '')[:100]])
    print('\nwrote %s.json and %s.tsv' % (a.out, a.out))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
