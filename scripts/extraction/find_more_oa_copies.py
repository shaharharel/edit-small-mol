#!/usr/bin/env python3
"""Second and third opinions on which "paywalled" papers actually have a free copy somewhere.

Unpaywall is one index, not the truth. It found direct PDFs for 181 of our 650 unreachable papers;
the remaining 469 are worth re-asking, because the indexes disagree:

  Semantic Scholar  surfaces `openAccessPdf` from its own crawl, including author copies on lab
                    pages and aggregator mirrors Unpaywall does not list. No key needed at modest
                    rates.
  OpenAlex          re-derives locations independently and separates `best_oa_location` from the
                    full `locations` list, so it sometimes has a repository copy Unpaywall missed.
  EuropePMC         is re-asked for a PMCID, because NIH/Wellcome author manuscripts appear months
                    after publication; a paper closed when we first checked can be open now.

Every hit is only a CANDIDATE. The lesson from the first pass stands: a reported open location was
a BindingDB data record in one case and a graphical-abstract JPEG in another, so nothing here is
trusted until `fetch_oa_pdfs.py` has verified the bytes are a PDF and that it yields article-length
text.

Output: `data/source_papers/extra_oa.json`, in the same shape `fetch_oa_pdfs.py` already consumes,
so the downloader needs no changes.
"""
import argparse
import collections
import json
import os
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PAPERS = os.path.join(ROOT, 'data', 'source_papers')
UA = 'edit-small-mol/1.0 (mailto:shaharh@quris.ai)'


def get(url, timeout=30):
    req = urllib.request.Request(url, headers={'User-Agent': UA, 'Accept': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def s2(doi):
    """Semantic Scholar openAccessPdf, if it has one."""
    u = ('https://api.semanticscholar.org/graph/v1/paper/DOI:%s?fields=openAccessPdf,title,'
         'externalIds' % urllib.parse.quote(doi))
    d = get(u)
    oa = (d or {}).get('openAccessPdf') or {}
    return oa.get('url'), (oa.get('status') or None)


def openalex(doi):
    """Every OpenAlex location that advertises a PDF."""
    d = get('https://api.openalex.org/works/doi:%s' % urllib.parse.quote(doi))
    out = []
    for l in (d.get('locations') or []):
        if l.get('pdf_url'):
            out.append({'pdf': l['pdf_url'], 'version': l.get('version'),
                        'host_type': 'repository' if not l.get('is_published') else 'publisher',
                        'license': l.get('license')})
    return out


def epmc_pmcid(pmid):
    """Re-ask EuropePMC: author manuscripts land after an embargo."""
    d = get('%s/search?query=EXT_ID:%s&resultType=core&format=json'
            % ('https://www.ebi.ac.uk/europepmc/webservices/rest', pmid))
    r = (d.get('resultList', {}).get('result') or [{}])[0]
    return r.get('pmcid'), r.get('isOpenAccess') == 'Y', r.get('inEPMC') == 'Y'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pause', type=float, default=0.35)
    ap.add_argument('--out', default=os.path.join(PAPERS, 'extra_oa.json'))
    # The missing-paper list was hardcoded to version A. Pointed at the version B corpus it
    # silently re-chased version A's 469 papers and wrote them into version B's directory --
    # the same paper fetched twice, into the wrong corpus.
    ap.add_argument('--missing', default=os.path.join(PAPERS, 'MISSING_PAPERS.json'),
                    help='list of papers to chase: [{pmid, doi, publisher?, n_expected_pairs?}]')
    ap.add_argument('--skip-unpaywall-done', default=os.path.join(PAPERS, 'unpaywall.json'),
                    help='index of copies already found, to avoid re-asking')
    a = ap.parse_args()

    miss = json.load(open(a.missing))
    up = (json.load(open(a.skip_unpaywall_done))
          if os.path.exists(a.skip_unpaywall_done) else {})
    already = {k for k, v in up.items()
               if any(l.get('pdf') for l in (v.get('locations') or []))}
    todo = [m for m in miss if m.get('doi') and m['doi'] not in already]
    todo.sort(key=lambda m: -(m.get('n_expected_pairs') or m.get('n_ligands') or 0))
    print('re-asking %d papers (%d expected pairs) that Unpaywall had no PDF for'
          % (len(todo), sum((m.get('n_expected_pairs') or 0) for m in todo)))

    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    src = collections.Counter()
    for i, m in enumerate(todo):
        doi = m['doi']
        if doi in out:
            continue
        locs = []
        try:
            u, status = s2(doi)
            if u:
                locs.append({'pdf': u, 'version': status, 'host_type': 'repository',
                             'license': None})
                src['semantic_scholar'] += 1
        except Exception:
            pass
        time.sleep(a.pause)
        try:
            ol = openalex(doi)
            if ol:
                locs.extend(ol)
                src['openalex'] += 1
        except Exception:
            pass
        time.sleep(a.pause)
        if not locs:
            try:
                pmc, isoa, inepmc = epmc_pmcid(m['pmid'])
                if pmc and (isoa or inepmc):
                    locs.append({'pdf': 'https://europepmc.org/articles/%s?pdf=render' % pmc,
                                 'version': 'acceptedVersion', 'host_type': 'repository',
                                 'license': None})
                    src['europepmc_new'] += 1
            except Exception:
                pass
            time.sleep(a.pause)
        # dedupe by url, keep insertion order
        seen, uniq = set(), []
        for l in locs:
            if l['pdf'] in seen:
                continue
            seen.add(l['pdf'])
            uniq.append(l)
        out[doi] = {'pmid': m['pmid'], 'pairs': m.get('n_expected_pairs') or 0,
                    'publisher': m.get('publisher') or (m.get('journal') or '?'),
                    'locations': uniq,
                    'is_oa': bool(uniq)}
        if (i + 1) % 25 == 0:
            json.dump(out, open(a.out, 'w'))
            found = sum(1 for v in out.values() if v['locations'])
            print('  %d/%d checked, %d with a candidate PDF' % (i + 1, len(todo), found),
                  flush=True)
    json.dump(out, open(a.out, 'w'))
    hit = {k: v for k, v in out.items() if v['locations']}
    print('\ncandidates found: %d papers, %d expected pairs'
          % (len(hit), sum(v['pairs'] for v in hit.values())))
    print('by index: %s' % dict(src))
    by = collections.Counter(v['publisher'] for v in hit.values())
    pr = collections.Counter()
    for v in hit.values():
        pr[v['publisher']] += v['pairs']
    for k, n in by.most_common():
        print('   %-10s %3d papers  %4d pairs' % (k, n, pr[k]))
    print('\nwrote %s  (unverified: run fetch_oa_pdfs.py --unpaywall %s)' % (a.out, a.out))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
