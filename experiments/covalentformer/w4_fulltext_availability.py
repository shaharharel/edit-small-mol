#!/usr/bin/env python
"""For the 655 publications behind our pocket-bearing SAR pairs, which full texts can we GET?

    python experiments/covalentformer/w4_fulltext_availability.py \
        --docs data/w3_analysis/w4_publication_docs.json \
        --out data/w3_analysis/w4_fulltext_availability.json

WHY THIS EXISTS. The earlier estimate called full-text access 0% because every one of these papers
carries an ACS or Elsevier DOI prefix. That conflates PUBLISHER with AVAILABILITY and is wrong:
an NIH- or Wellcome-funded J Med Chem paper is deposited in PubMed Central after its embargo and is
then freely and legitimately bulk-downloadable, whatever the DOI prefix says. Europe PMC reports,
per PubMed id, whether the record is `inEPMC`/`inPMC` (full text hosted) and `isOpenAccess` (the OA
subset, which permits bulk text mining). Those are the two flags that decide whether we need an
institutional proxy at all.

The distinction that matters for the plan:
  isOpenAccess = Y  -> fetchable AND minable in bulk by us, no credentials, no proxy.
  inEPMC = Y only   -> full text readable, but outside the OA subset; licence limits bulk mining.
  neither           -> needs the institutional subscription, i.e. a human on the university network.

Pairs are carried through so the answer is weighted by what each paper actually buys us; a paper
contributing 400 pairs is worth more effort than one contributing 12.

Europe PMC's REST search takes an OR of EXT_ID terms, so this batches ids rather than issuing 650
requests. Only the public Europe PMC endpoint is contacted, and only with PubMed ids.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from collections import Counter

EPMC = 'https://www.ebi.ac.uk/europepmc/webservices/rest/search'


def query(pmids):
    q = ' OR '.join('EXT_ID:%s' % p for p in pmids)
    url = '%s?%s' % (EPMC, urllib.parse.urlencode(
        {'query': q, 'resultType': 'core', 'format': 'json', 'pageSize': len(pmids) + 10}))
    with urllib.request.urlopen(url, timeout=90) as fh:
        return json.load(fh)['resultList']['result']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--docs', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--batch', type=int, default=40)
    a = ap.parse_args()

    docs = json.load(open(a.docs))
    by_pmid = {str(v['pmid']): (k, v) for k, v in docs.items() if v.get('pmid')}
    pmids = sorted(by_pmid)
    print('publications with a PubMed id  %d' % len(pmids))

    info = {}
    for i in range(0, len(pmids), a.batch):
        chunk = pmids[i:i + a.batch]
        for attempt in range(3):
            try:
                for r in query(chunk):
                    pid = str(r.get('pmid') or '')
                    if pid in by_pmid:
                        info[pid] = {
                            'isOpenAccess': r.get('isOpenAccess'),
                            'inEPMC': r.get('inEPMC'),
                            'inPMC': r.get('inPMC'),
                            'pmcid': r.get('pmcid'),
                            'license': r.get('license'),
                            'hasTextMinedTerms': r.get('hasTextMinedTerms'),
                        }
                break
            except Exception as e:                      # transient 5xx / timeout
                if attempt == 2:
                    print('  batch %d failed: %s' % (i, e))
                time.sleep(3 * (attempt + 1))
        print('  %d/%d resolved' % (len(info), len(pmids)), end='\r')
    print()

    tiers = Counter()
    pair_tiers = Counter()
    rows = {}
    for pid, (doc, v) in by_pmid.items():
        m = info.get(pid, {})
        if m.get('isOpenAccess') == 'Y':
            t = 'OA subset: bulk-minable, no credentials'
        elif m.get('inEPMC') == 'Y' or m.get('inPMC') == 'Y':
            t = 'in PMC/EPMC: readable, licence-limited'
        elif not m:
            t = 'not in Europe PMC at all'
        else:
            t = 'subscription only: needs the proxy'
        tiers[t] += 1
        pair_tiers[t] += v['pairs']
        rows[doc] = dict(v, pmid=pid, tier=t, **m)

    # the 5 publications with no PubMed id can only be reached by DOI
    nopmid = [k for k, v in docs.items() if not v.get('pmid')]
    if nopmid:
        tiers['no PubMed id (DOI only)'] += len(nopmid)
        pair_tiers['no PubMed id (DOI only)'] += sum(docs[k]['pairs'] for k in nopmid)
        for k in nopmid:
            rows[k] = dict(docs[k], pmid=None, tier='no PubMed id (DOI only)')

    nd = sum(tiers.values())
    npair = sum(pair_tiers.values())
    print('\n%-44s %6s %10s' % ('', 'docs', 'pairs'))
    for t, n in tiers.most_common():
        print('%-44s %4d (%4.1f%%) %7d (%4.1f%%)'
              % (t, n, 100.0 * n / nd, pair_tiers[t], 100.0 * pair_tiers[t] / max(1, npair)))

    free = (tiers['OA subset: bulk-minable, no credentials']
            + tiers['in PMC/EPMC: readable, licence-limited'])
    freep = (pair_tiers['OA subset: bulk-minable, no credentials']
             + pair_tiers['in PMC/EPMC: readable, licence-limited'])
    print('\nreachable WITHOUT the institutional proxy  %d docs (%.0f%%), %d pairs (%.0f%%)'
          % (free, 100.0 * free / nd, freep, 100.0 * freep / max(1, npair)))
    need = nd - free
    print('needs a human on the university network    %d docs, %d pairs'
          % (need, npair - freep))

    if a.out:
        json.dump(rows, open(a.out, 'w'), indent=1)
        print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
