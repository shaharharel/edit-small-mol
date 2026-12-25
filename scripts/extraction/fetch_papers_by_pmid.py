#!/usr/bin/env python3
"""Acquire full text for an arbitrary list of PubMed ids, in the order they are worth having.

Version A taught the cost of this step precisely: of 1,069 papers, EuropePMC served 419 as JATS XML
(39%), open-access PDF routes added 85 (8%), a human clicked 105 (10%), and 460 (43%) were simply
unobtainable. Version B is an order of magnitude larger, so acquisition -- not labelling -- is
where the effort goes, and it has to be ordered by value and resumable.

This handles the free, automated part and stops there:

  EUROPEPMC JATS. One query per batch of ids returns, per paper, whether a PMC full text exists and
  is open. Where it does, the XML is fetched. This is the backbone and it is the only source that
  gives tagged sections, so these papers need no PDF conversion at all.

  WHAT IT DOES NOT DO. Unpaywall, Semantic Scholar, OpenAlex, landing-page resolution and the
  PDF->text conversion are separate, already-written stages (`fetch_oa_pdfs.py`,
  `find_more_oa_copies.py`, `resolve_pdf_links.py`, `pdf_to_structured_text.py`). Run them after
  this one on whatever this leaves behind; splitting them keeps each stage resumable and keeps one
  flaky publisher from stalling the backbone.

Everything is keyed on pmid and skipped if already on disk, so re-running costs nothing and an
interrupted run resumes where it stopped.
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
EPMC = 'https://www.ebi.ac.uk/europepmc/webservices/rest'
UA = 'edit-small-mol/1.0 (mailto:shaharh@quris.ai)'


def get(url, timeout=60, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': UA})
            return urllib.request.urlopen(req, timeout=timeout).read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(1.5 * (k + 1))


def survey(pmids, pause):
    """-> {pmid: {pmcid, is_oa, in_epmc, title, journal, year, doi}} via batched EuropePMC queries."""
    out = {}
    for i in range(0, len(pmids), 40):
        chunk = pmids[i:i + 40]
        q = ' OR '.join('EXT_ID:%s' % p for p in chunk)
        url = '%s/search?query=%s&resultType=core&format=json&pageSize=100' % (
            EPMC, urllib.parse.quote(q))
        try:
            d = json.loads(get(url))
        except Exception as e:
            print('  survey batch %d failed: %s' % (i, str(e)[:60]), flush=True)
            continue
        for r in (d.get('resultList', {}).get('result') or []):
            pm = str(r.get('pmid') or '')
            if not pm:
                continue
            out[pm] = {'pmcid': r.get('pmcid'),
                       'is_oa': r.get('isOpenAccess') == 'Y',
                       'in_epmc': r.get('inEPMC') == 'Y',
                       'has_pdf': r.get('hasPDF') == 'Y',
                       'title': r.get('title'), 'journal': (r.get('journalInfo') or {})
                       .get('journal', {}).get('title'),
                       'year': r.get('pubYear'), 'doi': r.get('doi')}
        if (i // 40) % 10 == 0:
            print('  surveyed %d/%d' % (min(i + 40, len(pmids)), len(pmids)), flush=True)
        time.sleep(pause)
    return out


def fetch_jats(pmcid, dest, pause):
    """EuropePMC full text as JATS XML. -> True when a real article landed on disk."""
    url = '%s/%s/fullTextXML' % (EPMC, pmcid)
    try:
        body = get(url, timeout=120)
    except Exception:
        return False
    if len(body) < 5000 or b'<article' not in body[:20000]:
        return False
    open(dest, 'wb').write(body)
    time.sleep(pause)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pmids', required=True,
                    help='file with one pmid per line, OR a .tsv/.json candidate table')
    ap.add_argument('--outdir', default=os.path.join(ROOT, 'data', 'source_papers_v2'))
    ap.add_argument('--pause', type=float, default=0.1)
    ap.add_argument('--limit', type=int, default=0, help='stop after N papers (value-ordered)')
    ap.add_argument('--survey-only', action='store_true')
    ap.add_argument('--try-record-only', action='store_true',
                    help='also attempt PMC records that are not open access; measured '
                         'success rate is zero, so this is off by default')
    a = ap.parse_args()

    ft = os.path.join(a.outdir, 'fulltext')
    os.makedirs(ft, exist_ok=True)

    # accept a bare id list, or either of the candidate tables, so no glue is needed
    pmids, order = [], {}
    if a.pmids.endswith('.json'):
        rows = json.load(open(a.pmids))
        rows = [r for r in rows if r.get('pmid') and not r.get('already_mined')]
        rows.sort(key=lambda r: -(r.get('n_ligands') or 0))
        pmids = [str(r['pmid']) for r in rows]
        order = {str(r['pmid']): r.get('n_ligands') for r in rows}
    elif a.pmids.endswith('.tsv'):
        for r in csv.DictReader(open(a.pmids), delimiter='\t'):
            if r.get('pmid') and r.get('already_mined') != 'Y':
                pmids.append(r['pmid'])
                order[r['pmid']] = int(r.get('n_ligands') or 0)
        pmids.sort(key=lambda p: -order.get(p, 0))
    else:
        pmids = [l.strip() for l in open(a.pmids) if l.strip().isdigit()]
    pmids = list(dict.fromkeys(pmids))
    if a.limit:
        pmids = pmids[:a.limit]
    print('papers requested: %d  (ordered by distinct ligand count where known)' % len(pmids))

    have = {f[:-4] for f in os.listdir(ft) if f.endswith('.xml')}
    todo = [p for p in pmids if p not in have]
    print('already on disk: %d   to survey: %d' % (len(have), len(todo)))

    spath = os.path.join(a.outdir, 'survey.json')
    surv = json.load(open(spath)) if os.path.exists(spath) else {}
    need = [p for p in todo if p not in surv]
    if need:
        surv.update(survey(need, a.pause))
        json.dump(surv, open(spath, 'w'))
    print('survey records: %d' % len(surv))

    # `inEPMC` only means EuropePMC holds the RECORD; it does not mean the full text can be
    # served. Version A counted those as reachable and reported 613 obtainable papers when the
    # real figure was 419 -- 192 of them returned nothing. So open access is the primary gate and
    # the record-only group is attempted separately and counted separately, which keeps the
    # headline number honest.
    st = collections.Counter()
    oa = [p for p in todo if surv.get(p, {}).get('pmcid') and surv[p].get('is_oa')]
    record_only = [p for p in todo
                   if surv.get(p, {}).get('pmcid') and not surv[p].get('is_oa')
                   and surv[p].get('in_epmc')]
    # Record-only papers are not attempted by default. Version A measured 192 of 192
    # failures for this class, and this run added ~100 more without a single success: a
    # PMC id with no open-access flag means EuropePMC holds the bibliographic record and
    # serves no full text. Attempting them costs one request each for nothing, so they go
    # straight to the OA/PDF routes instead.
    openable = oa if not a.try_record_only else oa + record_only
    st['no_record'] = sum(1 for p in todo if p not in surv)
    st['no_pmcid'] = len(todo) - len(openable) - st['no_record']
    print('\nEuropePMC: %d open access, %d record-only (usually serve no full text), '
          '%d with no PMC id, %d with no record'
          % (len(oa), len(record_only), st['no_pmcid'], st['no_record']))
    if a.survey_only:
        print('(survey only -- rerun without --survey-only to download)')
    else:
        for i, pm in enumerate(openable):
            tag = 'oa' if pm in set(oa) else 'record_only'
            if fetch_jats(surv[pm]['pmcid'], os.path.join(ft, '%s.xml' % pm), a.pause):
                st['xml_' + tag] += 1
            else:
                st['failed_' + tag] += 1
            if (i + 1) % 50 == 0:
                print('  %d/%d fetched (%d ok: %d oa, %d record-only)'
                      % (i + 1, len(openable), st['xml_oa'] + st['xml_record_only'],
                         st['xml_oa'], st['xml_record_only']), flush=True)

    print('\n%s' % dict(st))
    total_have = len({f[:-4] for f in os.listdir(ft) if f.endswith('.xml')})
    print('full texts on disk: %d' % total_have)
    # what the later stages should chase
    rest = [p for p in todo if p not in set(openable)
            or p not in {f[:-4] for f in os.listdir(ft) if f.endswith('.xml')}]
    rest = [p for p in rest
            if p not in {f[:-4] for f in os.listdir(ft) if f.endswith('.xml')}]
    json.dump([{'pmid': p, 'doi': surv.get(p, {}).get('doi'),
                'journal': surv.get(p, {}).get('journal'),
                'n_ligands': order.get(p)} for p in rest],
              open(os.path.join(a.outdir, 'needs_oa_route.json'), 'w'), indent=1)
    print('papers needing the OA/PDF routes: %d -> %s'
          % (len(rest), os.path.join(a.outdir, 'needs_oa_route.json')))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
