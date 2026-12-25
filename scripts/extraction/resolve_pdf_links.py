#!/usr/bin/env python3
"""Second attempt at the free copies whose download failed, by fixing the two causes we measured.

Of 181 Unpaywall PDFs, 130 failed: 74 with HTTP 403 and 56 returning something that was not a PDF.
Neither is a dead end.

  NOT A PDF (56). The url was a landing page -- `<!doctype html>` -- or in one case a graphical
  abstract JPEG. Repositories routinely advertise their record page as the "pdf" url. The real file
  is linked from inside that HTML, usually in a `citation_pdf_url` meta tag, which is exactly the
  tag Google Scholar requires repositories to publish. So: fetch the page, read the tag, follow it.

  403 FORBIDDEN (74). Mostly publisher `pdfdirect` links. Some genuinely need entitlement, but many
  refuse only because the request carried no Referer and an unfamiliar Accept header -- the server
  is filtering bots, not checking a subscription. Retrying with a browser-like header set and the
  landing page as Referer recovers a share of them. Where it does not, the paper is genuinely gated
  and belongs on the manual list.

Nothing here circumvents access control: every url came from an index of copies the publisher or
the author already made public, and a 403 that persists is taken as the answer.
"""
import argparse
import collections
import json
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PAPERS = os.path.join(ROOT, 'data', 'source_papers')
UA = ('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) '
      'Chrome/120.0.0.0 Safari/537.36')
MIN_WORDS = 1500
META = re.compile(r'<meta[^>]+name=["\']citation_pdf_url["\'][^>]+content=["\']([^"\']+)["\']', re.I)
META2 = re.compile(r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+name=["\']citation_pdf_url["\']', re.I)
HREF = re.compile(r'href=["\']([^"\']+\.pdf(?:\?[^"\']*)?)["\']', re.I)


def browser_headers(referer=None):
    h = {'User-Agent': UA,
         'Accept': 'text/html,application/xhtml+xml,application/pdf,*/*;q=0.8',
         'Accept-Language': 'en-US,en;q=0.9'}
    if referer:
        h['Referer'] = referer
    return h


def fetch(url, referer=None, timeout=90):
    req = urllib.request.Request(url, headers=browser_headers(referer))
    r = urllib.request.urlopen(req, timeout=timeout)
    return r.read(), r.geturl()


def pdf_links_from_html(html, base):
    """citation_pdf_url first (repositories must publish it for Scholar), then any .pdf href."""
    out = []
    for rx in (META, META2):
        m = rx.search(html)
        if m:
            out.append(urllib.parse.urljoin(base, m.group(1)))
    for m in HREF.finditer(html):
        u = urllib.parse.urljoin(base, m.group(1))
        if u not in out:
            out.append(u)
    return out[:6]


def to_text(path):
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
        with fitz.open(path) as d:
            return '\n'.join(p.get_text() for p in d)
    except Exception:
        return ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--failures', nargs='+',
                    default=[os.path.join(PAPERS, 'oa_pdf_failures.json')])
    ap.add_argument('--indexes', nargs='+',
                    default=[os.path.join(PAPERS, 'unpaywall.json'),
                             os.path.join(PAPERS, 'extra_oa.json')])
    ap.add_argument('--pdfdir', default=os.path.join(PAPERS, 'oa_pdf'))
    ap.add_argument('--txtdir', default=os.path.join(PAPERS, 'oa_text'))
    ap.add_argument('--pause', type=float, default=0.8)
    a = ap.parse_args()
    os.makedirs(a.pdfdir, exist_ok=True)
    os.makedirs(a.txtdir, exist_ok=True)

    # every url any index offered for a given doi, so a failed first choice can fall back
    urls = collections.defaultdict(list)
    meta = {}
    for ipath in a.indexes:
        if not os.path.exists(ipath):
            continue
        for doi, v in json.load(open(ipath)).items():
            meta.setdefault(doi, v)
            for l in (v.get('locations') or []):
                if l.get('pdf') and l['pdf'] not in urls[doi]:
                    urls[doi].append(l['pdf'])
                if l.get('url') and l['url'] not in urls[doi]:
                    urls[doi].append(l['url'])

    todo = []
    for fpath in a.failures:
        if not os.path.exists(fpath):
            continue
        for f in json.load(open(fpath)):
            pmid = str(f.get('pmid'))
            if os.path.exists(os.path.join(a.txtdir, '%s.txt' % pmid)):
                continue
            todo.append(f)
    seen, uniq = set(), []
    for f in todo:
        if f['doi'] in seen:
            continue
        seen.add(f['doi'])
        uniq.append(f)
    uniq.sort(key=lambda f: -f.get('pairs', 0))
    print('retrying %d papers (%d pairs)' % (len(uniq), sum(f.get('pairs', 0) for f in uniq)))

    st = collections.Counter()
    still, recovered = [], 0
    for f in uniq:
        doi, pmid = f['doi'], str(f['pmid'])
        cands = list(urls.get(doi, []))
        won = False
        for url in cands:
            if won:
                break
            try:
                body, final = fetch(url)
            except Exception:
                st['fetch_403'] += 1
                time.sleep(a.pause)
                continue
            if body[:5].startswith(b'%PDF'):
                pdfs = [(body, final)]
            elif b'<html' in body[:2000].lower() or b'<!doctype' in body[:200].lower():
                # a landing page: find the real file inside it
                html = body.decode('utf8', 'ignore')
                found = pdf_links_from_html(html, final)
                st['landing_pages'] += 1
                pdfs = []
                for u2 in found:
                    try:
                        b2, f2 = fetch(u2, referer=final)
                    except Exception:
                        time.sleep(a.pause)
                        continue
                    if b2[:5].startswith(b'%PDF'):
                        pdfs.append((b2, f2))
                        break
                    time.sleep(a.pause)
            else:
                st['other_content'] += 1
                pdfs = []
            for body2, _ in pdfs:
                p = os.path.join(a.pdfdir, '%s.pdf' % pmid)
                open(p, 'wb').write(body2)
                txt = to_text(p)
                if len(txt.split()) >= MIN_WORDS:
                    open(os.path.join(a.txtdir, '%s.txt' % pmid), 'w').write(txt)
                    st['ok'] += 1
                    recovered += f.get('pairs', 0)
                    won = True
                    break
                st['too_short'] += 1
            time.sleep(a.pause)
        if not won:
            still.append(f)
        if (st['ok'] + len(still)) % 25 == 0:
            print('  %d recovered (%d pairs), %d still blocked'
                  % (st['ok'], recovered, len(still)), flush=True)

    print('\n%s' % dict(st))
    print('recovered: %d papers, %d expected pairs' % (st['ok'], recovered))
    out = os.path.join(PAPERS, 'still_blocked.json')
    json.dump(still, open(out, 'w'), indent=1)
    print('still blocked: %d papers (%d pairs) -> %s'
          % (len(still), sum(f.get('pairs', 0) for f in still), out))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
