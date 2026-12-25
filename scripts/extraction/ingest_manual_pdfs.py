#!/usr/bin/env python3
"""Take PDFs a human downloaded by hand and fold them into the mined corpus.

The 564 papers we could not fetch are not all gated: 54 are CC-licensed and merely sit behind a
Cloudflare challenge, and the rest open in one click for someone with an institutional session.
So the cheapest remaining route is a person with a browser. This script closes the loop on that:
it takes a directory of PDFs named however the publisher named them and works out which of our
source papers each one is.

IDENTIFICATION, in order of how much we trust it:

  DOI PRINTED IN THE PDF. Every publisher stamps the DOI on page 1. Extract the text, regex for
  `10.xxxx/...`, and match against the DOIs in `expected_pairs.json`. This is exact and needs no
  filename convention, which matters because the same folder holds `1-s2.0-S0223523422002641-main.pdf`
  and `Angew Chem Int Ed - 2025 - Spiske - Conformationally Restricted....pdf`.

  DOI RECONSTRUCTED FROM THE FILENAME. ACS names its downloads after the article id, so
  `acs.jmedchem.5c00958.pdf` is `10.1021/acs.jmedchem.5c00958` and the short forms `bi`, `cb`, `ml`,
  `jm` map onto their journal prefixes.

  TITLE OVERLAP. Last resort, and reported separately so a human can check it: token overlap
  between the PDF's first page and the expected title, accepted only above a high threshold.

A PDF that matches nothing is listed as unmatched rather than guessed at, because a wrong match
would silently attribute one paper's SAR rationale to another paper's pairs.

The source directory is never written to. Text lands in `oa_text/<pmid>.txt`, the same place the
automated downloader writes, so everything downstream is unchanged.
"""
import argparse
import collections
import json
import os
import re
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PAPERS = os.path.join(ROOT, 'data', 'source_papers')
MIN_WORDS = 1500
DOI_RX = re.compile(r'\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)', re.I)
# ACS download filenames are the article id; these are the journal prefixes we actually see
ACS_SHORT = {'bi': 'acs.biochem', 'cb': 'acschembio', 'ml': 'acsmedchemlett',
             'jm': 'acs.jmedchem', 'ja': 'jacs', 'ci': 'acs.jcim'}
STOP = set('the of and a an in for with to by on from as at is are its new novel'.split())


def pdf_text(path):
    """pdftotext -layout, falling back to PyMuPDF."""
    try:
        out = subprocess.run(['pdftotext', '-layout', '-q', path, '-'],
                             capture_output=True, timeout=240)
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


def clean_doi(d):
    """Strip the punctuation and trailing junk PDF text extraction drags along."""
    d = d.strip().rstrip('.,;)')
    d = re.sub(r'(?i)\.(pdf|xml|html)$', '', d)
    # a DOI glued to the next word by a missing space: cut at the first capital run after a letter
    return d.lower()


def dois_in_text(txt):
    """Every plausible DOI in the first stretch of the paper, most-likely first."""
    head = txt[:6000]
    seen, out = set(), []
    for m in DOI_RX.finditer(head):
        d = clean_doi(m.group(1))
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def doi_from_name(fn):
    """ACS and a few others name the file after the article id."""
    base = re.sub(r'\.pdf$', '', os.path.basename(fn), flags=re.I)
    base = re.sub(r'-main$', '', base)
    if re.match(r'^acs\.|^acschembio|^acsmedchemlett|^jacs', base, re.I):
        return '10.1021/%s' % base.lower()
    m = re.match(r'^([a-z]{2})(\d[a-z]?\d{5})$', base, re.I)
    if m and m.group(1).lower() in ACS_SHORT:
        return '10.1021/%s.%s' % (ACS_SHORT[m.group(1).lower()], m.group(2).lower())
    return None


def toks(s):
    return {w for w in re.findall(r'[a-z0-9]{3,}', (s or '').lower()) if w not in STOP}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=os.path.join(PAPERS, 'manual_pdf'),
                    help='directory of hand-downloaded PDFs (read only)')
    ap.add_argument('--txtdir', default=os.path.join(PAPERS, 'oa_text'))
    ap.add_argument('--pdfdir', default=os.path.join(PAPERS, 'oa_pdf'))
    ap.add_argument('--title-threshold', type=float, default=0.6)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.txtdir, exist_ok=True)
    os.makedirs(a.pdfdir, exist_ok=True)

    ep = json.load(open(os.path.join(PAPERS, 'expected_pairs.json')))
    by_doi = {}
    for pm, v in ep.items():
        if v.get('doi'):
            by_doi[v['doi'].lower()] = pm
    have = {f[:-4] for f in os.listdir(os.path.join(PAPERS, 'fulltext')) if f.endswith('.xml')}
    have |= {f[:-4] for f in os.listdir(a.txtdir) if f.endswith('.txt')}

    pdfs = sorted(f for f in os.listdir(a.src) if f.lower().endswith('.pdf'))
    print('%d PDFs in %s' % (len(pdfs), a.src))

    st = collections.Counter()
    gained, rows, unmatched = 0, [], []
    for fn in pdfs:
        path = os.path.join(a.src, fn)
        txt = pdf_text(path)
        nw = len(txt.split())
        if nw < MIN_WORDS:
            st['unreadable'] += 1
            unmatched.append({'file': fn, 'why': 'only %d words extracted' % nw})
            continue
        pm, how = None, None
        for d in dois_in_text(txt):
            if d in by_doi:
                pm, how = by_doi[d], 'doi-in-pdf'
                break
        if not pm:
            d = doi_from_name(fn)
            if d and d.lower() in by_doi:
                pm, how = by_doi[d.lower()], 'doi-from-filename'
        if not pm:
            ht = toks(txt[:1200])
            best, bestsc = None, 0.0
            for pmid, v in ep.items():
                t = toks(v.get('title'))
                if not t:
                    continue
                sc = len(t & ht) / float(len(t))
                if sc > bestsc:
                    best, bestsc = pmid, sc
            if bestsc >= a.title_threshold:
                pm, how = best, 'title-overlap=%.2f' % bestsc
        if not pm:
            st['unmatched'] += 1
            unmatched.append({'file': fn, 'why': 'no DOI or title match',
                              'dois_seen': dois_in_text(txt)[:3]})
            continue

        v = ep[pm]
        npairs = len(v['pairs'])
        already = pm in have
        rows.append({'file': fn, 'pmid': pm, 'doi': v.get('doi'), 'how': how,
                     'pairs': npairs, 'already_had': already, 'words': nw,
                     'title': v.get('title')})
        st['matched'] += 1
        if already:
            st['duplicate'] += 1
            continue
        st['new'] += 1
        gained += npairs
        if not a.dry_run:
            open(os.path.join(a.txtdir, '%s.txt' % pm), 'w').write(txt)
            dst = os.path.join(a.pdfdir, '%s.pdf' % pm)
            if not os.path.exists(dst):
                shutil.copy2(path, dst)

    rows.sort(key=lambda r: -r['pairs'])
    print('\n%s' % dict(st))
    print('NEW papers ingested: %d   expected pairs gained: %d' % (st['new'], gained))
    print('\n%-6s %-6s %-18s %s' % ('pairs', 'pmid', 'how', 'title'))
    for r in rows:
        print('%-6d %-6s %-18s %s%s' % (r['pairs'], r['pmid'], r['how'],
                                        (r['title'] or '')[:58],
                                        '   [already had]' if r['already_had'] else ''))
    if unmatched:
        print('\nUNMATCHED (%d) -- not guessed at, needs a human eye:' % len(unmatched))
        for u in unmatched:
            print('   %s  %s' % (u['file'][:60], u['why']))
    out = os.path.join(PAPERS, 'manual_ingest_report.json')
    json.dump({'matched': rows, 'unmatched': unmatched, 'stats': dict(st),
               'pairs_gained': gained}, open(out, 'w'), indent=1)
    print('\nwrote %s' % out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
