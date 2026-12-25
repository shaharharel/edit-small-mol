#!/usr/bin/env python3
"""What we have, what we are missing, and which missing papers are worth a human's clicks.

Three groups, and the distinction is the whole point of this report:

  CC-LICENSED BUT UNREACHABLE. Legally open to anyone, and we still failed to download it, because
  the host answers automated requests with a Cloudflare challenge. One CC BY Elsevier paper refused
  curl and WebFetch from five separate hosts while a browser gets it in one click. These are the
  best manual targets by a wide margin: no subscription needed, no permission question, just a
  browser. The Crossref `license` field identifies them cheaply.

  EMBARGOED IN PMC. Deposited and dated: one paper opens 2027-01-08. Not worth a click now; worth a
  diary entry.

  GENUINELY GATED. Needs the institution's subscription. Ranked by expected pairs so a human can
  stop when the value runs out -- the distribution is steep, and the top 25 are usually worth more
  than the next 200.

Every row carries the candidate urls the indexes offered, so a person can try the repository copy
before the publisher's, and the pair count so they know what each click buys.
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
P = os.path.join(ROOT, 'data', 'source_papers')
UA = 'edit-small-mol/1.0 (mailto:shaharh@quris.ai)'
OPEN_LIC = ('creativecommons.org/licenses', 'creativecommons.org/publicdomain',
            'elsevier.com/open-access/userlicense')


def crossref_license(doi):
    """-> (license_url or None, is_open_license). Cheap, and it catches OA that Unpaywall misses."""
    try:
        u = 'https://api.crossref.org/works/%s' % urllib.parse.quote(doi)
        req = urllib.request.Request(u, headers={'User-Agent': UA})
        m = json.load(urllib.request.urlopen(req, timeout=25))['message']
    except Exception:
        return None, False
    for l in (m.get('license') or []):
        url = (l.get('URL') or '').lower()
        if any(k in url for k in OPEN_LIC):
            return l.get('URL'), True
    lic = (m.get('license') or [{}])[0].get('URL')
    return lic, False


def pmc_embargo(pmid):
    """-> release date string if EuropePMC says it is deposited but not yet open."""
    try:
        u = ('https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:%s'
             '&resultType=core&format=json' % pmid)
        req = urllib.request.Request(u, headers={'User-Agent': UA})
        r = (json.load(urllib.request.urlopen(req, timeout=25))
             .get('resultList', {}).get('result') or [{}])[0]
    except Exception:
        return None
    if r.get('pmcid') and r.get('inEPMC') != 'Y':
        return r.get('firstPublicationDate') or 'deposited, not yet open'
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--licence-check', type=int, default=0,
                    help='run the Crossref licence sweep over the top N missing papers')
    ap.add_argument('--pause', type=float, default=0.12)
    a = ap.parse_args()

    ep = json.load(open(os.path.join(P, 'expected_pairs.json')))
    have = {f[:-4] for f in os.listdir(os.path.join(P, 'fulltext')) if f.endswith('.xml')}
    oadir = os.path.join(P, 'oa_text')
    have_oa = {f[:-4] for f in os.listdir(oadir)} if os.path.isdir(oadir) else set()
    allhave = have | have_oa
    npairs = lambda s: sum(len(ep[p]['pairs']) for p in s if p in ep)
    total_pairs = sum(len(v['pairs']) for v in ep.values())

    print('=' * 78)
    print('PAPERS WE HAVE vs ALL')
    print('=' * 78)
    print('  all source papers behind our training rows : %4d   %5d expected pairs'
          % (len(ep), total_pairs))
    print('  EuropePMC full-text XML                    : %4d   %5d pairs' % (len(have), npairs(have)))
    print('  free PDFs converted to text                : %4d   %5d pairs'
          % (len(have_oa), npairs(have_oa)))
    print('  ----------------------------------------------------------------')
    print('  IN HAND                                    : %4d   %5d pairs   (%.0f%% papers, %.0f%% pairs)'
          % (len(allhave), npairs(allhave), 100.0 * len(allhave) / len(ep),
             100.0 * npairs(allhave) / total_pairs))
    miss = sorted((p for p in ep if p not in allhave),
                  key=lambda p: -len(ep[p]['pairs']))
    print('  MISSING                                    : %4d   %5d pairs'
          % (len(miss), npairs(miss)))

    # candidate urls any index offered, so a human can try a repository copy first
    cand = collections.defaultdict(list)
    for idx in ('unpaywall.json', 'extra_oa.json'):
        f = os.path.join(P, idx)
        if not os.path.exists(f):
            continue
        for doi, v in json.load(open(f)).items():
            pm = str(v.get('pmid'))
            for l in (v.get('locations') or []):
                for u in (l.get('pdf'), l.get('url')):
                    if u and u not in cand[pm]:
                        cand[pm].append(u)

    rows = []
    for pm in miss:
        v = ep[pm]
        rows.append({'pmid': pm, 'doi': v.get('doi'), 'journal': v.get('journal'),
                     'year': v.get('year'), 'title': v.get('title'),
                     'expected_pairs': len(v['pairs']),
                     'doi_url': 'https://doi.org/%s' % v['doi'] if v.get('doi') else '',
                     'pubmed_url': 'https://pubmed.ncbi.nlm.nih.gov/%s/' % pm,
                     'candidate_urls': cand.get(pm, []),
                     'n_candidates': len(cand.get(pm, []))})

    if a.licence_check:
        print('\nrunning Crossref licence sweep over the top %d missing papers...' % a.licence_check)
        for r in rows[:a.licence_check]:
            if not r['doi']:
                continue
            lic, isopen = crossref_license(r['doi'])
            r['license'] = lic
            r['open_license'] = isopen
            time.sleep(a.pause)
        openlic = [r for r in rows[:a.licence_check] if r.get('open_license')]
        print('  CC/open-licensed but still unreachable: %d papers, %d pairs'
              % (len(openlic), sum(r['expected_pairs'] for r in openlic)))
        print('  -> these need only a browser, no subscription')

    out = os.path.join(P, 'GAP_missing_papers.json')
    json.dump(rows, open(out, 'w'), indent=1)
    tsv = os.path.join(P, 'GAP_missing_papers.tsv')
    with open(tsv, 'w', newline='') as fh:
        w = csv.writer(fh, delimiter='\t')
        w.writerow(['rank', 'expected_pairs', 'open_license', 'doi_url', 'journal', 'year',
                    'pmid', 'n_candidates', 'best_candidate_url', 'title'])
        for i, r in enumerate(rows, 1):
            w.writerow([i, r['expected_pairs'], 'YES' if r.get('open_license') else '',
                        r['doi_url'], (r['journal'] or '')[:30], r['year'], r['pmid'],
                        r['n_candidates'],
                        r['candidate_urls'][0] if r['candidate_urls'] else '',
                        (r['title'] or '')[:90]])
    print('\nwrote %s' % tsv)
    print('wrote %s' % out)

    cum = 0
    print('\nHOW FAR A HUMAN GETS, clicking in value order:')
    for i, r in enumerate(rows, 1):
        cum += r['expected_pairs']
        if i in (10, 25, 50, 100, 200, len(rows)):
            print('   top %4d papers -> %5d pairs (%.0f%% of the missing, %.0f%% of all)'
                  % (i, cum, 100.0 * cum / npairs(miss), 100.0 * cum / total_pairs))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
