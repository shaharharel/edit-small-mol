#!/usr/bin/env python3
"""Download the legitimately-free copies Unpaywall found, and convert them to text.

WHY THIS EXISTS. 650 of our 1,069 source papers are not in EuropePMC, and manual download does not
scale. Unpaywall indexes free copies the publisher or the author has already made public: author
manuscripts in institutional repositories (UNC's CDR, DOE's OSTI), publisher-hosted open articles,
and preprints. Measured over the missing set: 155 papers with a direct PDF covering 1,516 expected
pairs, and 66 of those are ACS -- the publisher with no TDM API at all. NIH- and DOE-funded work is
deposited by mandate, so the paywall has holes that require no credentials to walk through.

TWO TRAPS, both seen in the data:

  A LOCATION IS NOT AN ARTICLE. Unpaywall reported 10.1021/acs.jmedchem.6b01694 as open; it
  resolves to a BindingDB data entry. Another pointed at `...-ga1_lrg.jpg`, a graphical abstract.
  So every download is verified: it must be a real PDF (%PDF magic bytes) and must yield enough
  extracted words to be an article rather than a cover page.

  AN AUTHOR MANUSCRIPT IS NOT THE TYPESET PAPER. Repository copies are usually the accepted
  manuscript: same text, different pagination, and the SI is often absent. Good enough for mining
  rationale, so `version` is recorded rather than filtered, and the caller can prefer
  publishedVersion when both exist.

Output: `data/source_papers/oa_pdf/<pmid>.pdf` and `.../oa_text/<pmid>.txt`, plus a report.
"""
import argparse
import collections
import json
import os
import re
import subprocess
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PAPERS = os.path.join(ROOT, 'data', 'source_papers')
UA = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36'
MIN_WORDS = 1500          # below this it is a cover page, abstract stub or landing page


def best_location(locs):
    """Prefer a published version, then any repository PDF. Returns (url, host_type, version)."""
    cands = [l for l in (locs or []) if l.get('pdf')]
    if not cands:
        return None, None, None
    cands.sort(key=lambda l: (0 if l.get('version') == 'publishedVersion' else 1,
                              0 if l.get('host_type') == 'publisher' else 1))
    l = cands[0]
    return l['pdf'], l.get('host_type'), l.get('version')


def pdf_to_text(path):
    """pdftotext -layout, falling back to PyMuPDF. '' when neither yields anything."""
    try:
        out = subprocess.run(['pdftotext', '-layout', '-q', path, '-'],
                             capture_output=True, timeout=180)
        if out.stdout:
            t = out.stdout.decode('utf8', 'ignore')
            if len(t.split()) >= MIN_WORDS:
                return t
    except Exception:
        pass
    try:
        import fitz
        with fitz.open(path) as doc:
            return '\n'.join(p.get_text() for p in doc)
    except Exception:
        return ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--unpaywall', default=os.path.join(PAPERS, 'unpaywall.json'))
    ap.add_argument('--pdfdir', default=os.path.join(PAPERS, 'oa_pdf'))
    ap.add_argument('--txtdir', default=os.path.join(PAPERS, 'oa_text'))
    ap.add_argument('--pause', type=float, default=1.0,
                    help='seconds between requests. These are ordinary public URLs, but they are '
                         'other people the courteous default is one request per second.')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.pdfdir, exist_ok=True)
    os.makedirs(a.txtdir, exist_ok=True)
    up = json.load(open(a.unpaywall))

    jobs = []
    for doi, v in up.items():
        url, host, ver = best_location(v.get('locations'))
        if url:
            jobs.append((v.get('pmid'), doi, url, host, ver, v.get('pairs', 0),
                         v.get('publisher')))
    jobs.sort(key=lambda j: -j[5])
    if a.limit:
        jobs = jobs[:a.limit]
    print('candidate PDFs: %d  (%d expected pairs)' % (len(jobs), sum(j[5] for j in jobs)))

    st = collections.Counter()
    got_pairs = 0
    report = []
    for pmid, doi, url, host, ver, pairs, pub in jobs:
        tpath = os.path.join(a.txtdir, '%s.txt' % pmid)
        ppath = os.path.join(a.pdfdir, '%s.pdf' % pmid)
        if os.path.exists(tpath) and os.path.getsize(tpath) > 20000:
            st['cached'] += 1
            got_pairs += pairs
            continue
        try:
            req = urllib.request.Request(url, headers={'User-Agent': UA, 'Accept': 'application/pdf,*/*'})
            body = urllib.request.urlopen(req, timeout=120).read()
        except Exception as e:
            st['fetch_failed'] += 1
            report.append({'pmid': pmid, 'doi': doi, 'why': 'fetch: %s' % str(e)[:60], 'pairs': pairs})
            time.sleep(a.pause)
            continue
        # a free "location" is routinely a landing page, a data record or a figure
        if not body[:5].startswith(b'%PDF'):
            st['not_a_pdf'] += 1
            report.append({'pmid': pmid, 'doi': doi, 'why': 'not a PDF (%s)' % body[:24],
                           'pairs': pairs})
            time.sleep(a.pause)
            continue
        open(ppath, 'wb').write(body)
        txt = pdf_to_text(ppath)
        nw = len(txt.split())
        if nw < MIN_WORDS:
            st['too_short'] += 1
            report.append({'pmid': pmid, 'doi': doi, 'why': 'only %d words' % nw, 'pairs': pairs})
            time.sleep(a.pause)
            continue
        open(tpath, 'w').write(txt)
        st['ok'] += 1
        got_pairs += pairs
        if st['ok'] % 10 == 0:
            print('  %d ok, %d pairs recovered' % (st['ok'], got_pairs), flush=True)
        time.sleep(a.pause)

    print('\n%s' % dict(st))
    print('expected pairs now reachable from these PDFs: %d' % got_pairs)
    json.dump(report, open(os.path.join(PAPERS, 'oa_pdf_failures.json'), 'w'), indent=1)
    print('failures listed in %s' % os.path.join(PAPERS, 'oa_pdf_failures.json'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
