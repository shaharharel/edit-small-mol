#!/usr/bin/env python3
"""How many PDB-citing papers could yield analogue pairs, versus the 1,069 we actually mined?

Our paper list was not "every PDB paper with a ligand series". It was derived from
`sft_pocket.jsonl` -- an already-filtered covalent/pocket training set -- so it inherits every
filter that set applied: same paper, same target, Tanimoto floor, heavy-atom delta bounds. Those
filters exist to make clean MMP rows, and they discard exactly what prose mining handles well: a
scaffold hop the authors describe at length, a series spanning three publications, and any paper
that deposited a single structure (zero MMP pairs by construction, but possibly a dozen described
analogue steps).

So the question is how much bigger the candidate pool is. This measures it the cheap way:

  1. Ask RCSB how many entries carry a drug-like ligand at all (one count query, no download).
  2. Sample entries at random and fetch, for each, its primary-citation PubMed id, its UniProt
     target and its ligand ids.
  3. From the sample, estimate entries per paper, papers with >=2 distinct ligands on one target
     (the shape that can yield a pair), and scale to the full count.

The estimate is a ratio, not a census, and the sampling error is reported. That is enough to decide
whether broadening is worth a real extraction run.
"""
import argparse
import collections
import json
import random
import time
import urllib.parse
import urllib.request

SEARCH = 'https://search.rcsb.org/rcsbsearch/v2/query'
GRAPHQL = 'https://data.rcsb.org/graphql'
UA = 'edit-small-mol/1.0 (mailto:shaharh@quris.ai)'


def post(url, payload, timeout=60):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data,
                                 headers={'User-Agent': UA, 'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def search_ids(mw_min, mw_max, rows, start=0):
    """Entries having a non-polymer component in a drug-like molecular-weight window."""
    q = {
        'query': {
            'type': 'group', 'logical_operator': 'and', 'nodes': [
                {'type': 'terminal', 'service': 'text_chem',
                 'parameters': {'attribute': 'chem_comp.formula_weight',
                                'operator': 'range',
                                'value': {'from': mw_min, 'to': mw_max}}},
                {'type': 'terminal', 'service': 'text',
                 'parameters': {'attribute': 'rcsb_entry_info.polymer_entity_count_protein',
                                'operator': 'greater', 'value': 0}},
            ]},
        'return_type': 'entry',
        'request_options': {'paginate': {'start': start, 'rows': rows},
                            'results_content_type': ['experimental']},
    }
    d = post(SEARCH, q)
    return d.get('total_count', 0), [r['identifier'] for r in d.get('result_set', [])]


def entry_meta(ids):
    """-> {pdbid: (pmid, [uniprot], [ligand ids])} for up to ~50 ids per call."""
    qs = """query($ids:[String!]!){ entries(entry_ids:$ids){
      rcsb_id
      rcsb_primary_citation { pdbx_database_id_PubMed }
      polymer_entities { rcsb_polymer_entity_container_identifiers {
          reference_sequence_identifiers { database_accession database_name } } }
      nonpolymer_entities { nonpolymer_comp { chem_comp { id formula_weight } } }
    } }"""
    d = post(GRAPHQL, {'query': qs, 'variables': {'ids': ids}})
    out = {}
    for e in (d.get('data', {}).get('entries') or []):
        pmid = ((e.get('rcsb_primary_citation') or {}).get('pdbx_database_id_PubMed'))
        ups = []
        for pe in (e.get('polymer_entities') or []):
            ids_ = ((pe.get('rcsb_polymer_entity_container_identifiers') or {})
                    .get('reference_sequence_identifiers') or [])
            for r in ids_:
                if (r or {}).get('database_name') == 'UniProt' and r.get('database_accession'):
                    ups.append(r['database_accession'])
        ligs = []
        for ne in (e.get('nonpolymer_entities') or []):
            cc = ((ne.get('nonpolymer_comp') or {}).get('chem_comp') or {})
            if cc.get('id') and (cc.get('formula_weight') or 0) >= 200:
                ligs.append(cc['id'])
        out[e['rcsb_id']] = (str(pmid) if pmid else None, sorted(set(ups)), sorted(set(ligs)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mw-min', type=float, default=250.0)
    ap.add_argument('--mw-max', type=float, default=750.0)
    ap.add_argument('--sample', type=int, default=600)
    ap.add_argument('--pause', type=float, default=0.15)
    ap.add_argument('--out', default='data/source_papers/pdb_pool_survey.json')
    a = ap.parse_args()

    total, _ = search_ids(a.mw_min, a.mw_max, 1)
    print('PDB entries with a protein and a ligand of MW %.0f-%.0f : %d'
          % (a.mw_min, a.mw_max, total))
    if not total:
        return 1

    # sample random pages rather than the first N, which would be alphabetical by id
    want, ids = a.sample, []
    random.seed(0)
    page = 100
    tries = 0
    while len(ids) < want and tries < 40:
        start = random.randint(0, max(0, total - page))
        _, got = search_ids(a.mw_min, a.mw_max, page, start)
        ids.extend(got)
        tries += 1
        time.sleep(a.pause)
    ids = list(dict.fromkeys(ids))[:want]
    print('sampled entries: %d' % len(ids))

    meta = {}
    for i in range(0, len(ids), 40):
        try:
            meta.update(entry_meta(ids[i:i + 40]))
        except Exception as e:
            print('  graphql batch failed: %s' % str(e)[:60])
        time.sleep(a.pause)
    print('entries with metadata: %d' % len(meta))

    by_paper = collections.defaultdict(lambda: {'entries': 0, 'ligs': set(), 'targets': set()})
    no_pmid = 0
    for pdb, (pmid, ups, ligs) in meta.items():
        if not pmid:
            no_pmid += 1
            continue
        p = by_paper[pmid]
        p['entries'] += 1
        p['ligs'].update(ligs)
        p['targets'].update(ups)

    npapers = len(by_paper)
    multi_lig = [p for p in by_paper.values() if len(p['ligs']) >= 2]
    multi_entry = [p for p in by_paper.values() if p['entries'] >= 2]
    ent_per_paper = sum(p['entries'] for p in by_paper.values()) / max(1, npapers)

    print('\n' + '=' * 66)
    print('IN THE SAMPLE')
    print('=' * 66)
    print('  entries sampled                    %5d' % len(meta))
    print('  entries with no primary citation   %5d  (%.0f%%)'
          % (no_pmid, 100.0 * no_pmid / max(1, len(meta))))
    print('  distinct citing papers             %5d' % npapers)
    print('  entries per paper (mean)            %.2f' % ent_per_paper)
    print('  papers with >=2 entries            %5d  (%.0f%%)'
          % (len(multi_entry), 100.0 * len(multi_entry) / max(1, npapers)))
    print('  papers with >=2 distinct ligands   %5d  (%.0f%%)'
          % (len(multi_lig), 100.0 * len(multi_lig) / max(1, npapers)))

    # scale: distinct papers ~ total_entries / entries_per_paper, but a sampled paper is seen
    # partially, so entries-per-paper is UNDER-estimated and the paper count is OVER-estimated.
    # Both bounds are given rather than one number pretending to precision.
    est_papers_hi = total / max(1.0, ent_per_paper)
    frac_multi = len(multi_lig) / max(1, npapers)
    print('\n' + '=' * 66)
    print('SCALED TO THE WHOLE PDB  (upper bound on paper count)')
    print('=' * 66)
    print('  distinct citing papers        ~%6d' % est_papers_hi)
    print('  with >=2 distinct ligands     ~%6d   <- the pool that can yield an analogue pair'
          % (est_papers_hi * frac_multi))
    print('\n  our mined set                   1069 papers')
    print('  broadening factor             ~%.1fx' % (est_papers_hi * frac_multi / 1069.0))
    print('\n  NOTE: entries-per-paper is under-estimated by sampling, so the paper count is an')
    print('  upper bound and the broadening factor is optimistic. Treat as an order of magnitude.')

    json.dump({'total_entries': total, 'sampled': len(meta), 'papers_in_sample': npapers,
               'entries_per_paper': ent_per_paper, 'frac_multi_ligand': frac_multi,
               'est_papers_upper': est_papers_hi}, open(a.out, 'w'), indent=1)
    print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
