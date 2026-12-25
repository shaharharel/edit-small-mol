#!/usr/bin/env python3
"""Survey and fetch the source papers behind our PDB-derived training rows.

WHY PAPERS. Our labelled sentences demand a destination residue ("redirect X toward LYS369") and
that clause fails every independent review, because the labellers could see the analogue crystal and
the model cannot. Authors state their design intent in prose, before any structure existed, so the
primary literature is the one source of supervision that does not require seeing the answer. 97.3%
of training rows (8,677 of 8,917) carry a PubMed citation through their PDB entry, from 1,069
distinct papers.

WHY RESIDUE AND REGION BOTH. Measured on two open papers: a med-chem SAR paper named regions 72
times and residues 22 (gatekeeper, hinge, aD-1, DFG), while a structure-led paper named residues 23
times and regions 6 (R911, D912, R953, C909). Our source papers all deposited a structure, so they
skew structure-led. Note also that chemists write `C909`, never `CYS909`: a first pass matching only
the three-letter form returned zero residues on a paper that names six, so both conventions are
required or the join silently finds nothing.

This script only surveys and downloads. Extraction is a separate step, because fetching is cheap and
repeatable while extraction is not.

Outputs, under `data/source_papers/`:
  survey.json     {pmid: {pmcid, is_oa, in_pmc, doi, journal, year, title, n_rows, pdbs}}
  fulltext/<pmid>.xml   JATS full text, for the open-access subset only
"""
import argparse
import collections
import gzip
import json
import os
import re
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
SFT = os.path.join(ROOT, 'experiments', 'covalentformer', 'v6', 'sft_out_g3g4', 'sft_pocket.jsonl')
MIRROR = os.path.join(ROOT, 'data', 'pdb_mirror', 'cif')
OUTDIR = os.path.join(ROOT, 'data', 'source_papers')
EPMC = 'https://www.ebi.ac.uk/europepmc/webservices/rest'
UA = 'edit-small-mol/1.0 (mailto:shaharh@quris.ai)'


def cif_field(text, pattern):
    m = re.search(pattern, text, re.S)
    if not m:
        return None
    v = next((x for x in m.groups() if x), None)
    v = v.strip() if v else None
    return None if v in ('?', '.') else v


def rows_by_paper(sft, mirror):
    """-> {pmid: {'n_rows': int, 'pdbs': [...], 'doi': str|None}} from the training rows."""
    rows = [json.loads(l) for l in open(sft)]
    by_pdb = collections.Counter(r['pdb'] for r in rows)
    out = {}
    for pdb, n in by_pdb.items():
        p = os.path.join(mirror, '%s.cif.gz' % pdb)
        if not os.path.exists(p):
            continue
        t = gzip.open(p, 'rt', errors='ignore').read(250000)
        pmid = cif_field(t, r'_citation\.pdbx_database_id_PubMed\s+(\S+)')
        if not pmid:
            continue
        d = out.setdefault(pmid, {'n_rows': 0, 'pdbs': [],
                                  'doi': cif_field(t, r'_citation\.pdbx_database_id_DOI\s+(\S+)')})
        d['n_rows'] += n
        d['pdbs'].append(pdb)
    return out


def survey(pmids, batch, pause):
    """EuropePMC core metadata for many pmids, batched with OR queries."""
    out = {}
    for i in range(0, len(pmids), batch):
        chunk = pmids[i:i + batch]
        q = ' OR '.join('EXT_ID:%s' % p for p in chunk)
        url = '%s/search?%s' % (EPMC, urllib.parse.urlencode(
            {'query': q, 'resultType': 'core', 'format': 'json', 'pageSize': len(chunk)}))
        try:
            req = urllib.request.Request(url, headers={'User-Agent': UA})
            d = json.load(urllib.request.urlopen(req, timeout=90))
        except Exception as e:
            print('  batch %d failed: %s' % (i // batch, str(e)[:70]), flush=True)
            time.sleep(3.0)
            continue
        for r in d.get('resultList', {}).get('result', []):
            pid = r.get('pmid') or r.get('id')
            out[str(pid)] = {
                'pmcid': r.get('pmcid'), 'is_oa': r.get('isOpenAccess') == 'Y',
                'in_pmc': r.get('inPMC') == 'Y', 'in_epmc': r.get('inEPMC') == 'Y',
                'doi': r.get('doi'), 'title': (r.get('title') or '')[:300],
                'journal': (r.get('journalInfo') or {}).get('journal', {}).get('title'),
                'year': (r.get('journalInfo') or {}).get('yearOfPublication'),
            }
        print('  %d/%d surveyed' % (len(out), len(pmids)), flush=True)
        time.sleep(pause)
    return out


def fetch_fulltext(surv, outdir, pause):
    """Download JATS full text for every entry EuropePMC will serve it for."""
    os.makedirs(outdir, exist_ok=True)
    got, skipped, failed = 0, 0, 0
    for pmid, v in sorted(surv.items(), key=lambda kv: -(kv[1].get('n_rows') or 0)):
        pmc = v.get('pmcid')
        if not pmc or not (v.get('is_oa') or v.get('in_epmc')):
            skipped += 1
            continue
        dest = os.path.join(outdir, '%s.xml' % pmid)
        if os.path.exists(dest) and os.path.getsize(dest) > 2000:
            got += 1
            continue
        try:
            req = urllib.request.Request('%s/%s/fullTextXML' % (EPMC, pmc),
                                         headers={'User-Agent': UA})
            body = urllib.request.urlopen(req, timeout=90).read()
        except Exception:
            failed += 1
            time.sleep(pause)
            continue
        if len(body) < 2000 or b'<article' not in body[:4000]:
            failed += 1
        else:
            open(dest, 'wb').write(body)
            got += 1
        time.sleep(pause)
    return got, skipped, failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sft', default=SFT)
    ap.add_argument('--outdir', default=OUTDIR)
    ap.add_argument('--batch', type=int, default=40)
    ap.add_argument('--pause', type=float, default=0.15)
    ap.add_argument('--no-fetch', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    spath = os.path.join(a.outdir, 'survey.json')

    local = rows_by_paper(a.sft, MIRROR)
    print('papers behind training rows: %d (covering %d rows)'
          % (len(local), sum(v['n_rows'] for v in local.values())))

    surv = json.load(open(spath)) if os.path.exists(spath) else {}
    todo = [p for p in local if p not in surv]
    print('surveying %d papers (%d cached)' % (len(todo), len(surv)))
    if todo:
        surv.update(survey(todo, a.batch, a.pause))
    for p, v in local.items():
        surv.setdefault(p, {})
        surv[p].update({'n_rows': v['n_rows'], 'pdbs': sorted(v['pdbs']),
                        'doi': surv.get(p, {}).get('doi') or v['doi']})
    json.dump(surv, open(spath, 'w'), indent=1)
    print('wrote %s' % spath)

    oa = {p: v for p, v in surv.items() if v.get('is_oa')}
    epmc = {p: v for p, v in surv.items() if v.get('in_epmc') and not v.get('is_oa')}
    closed = {p: v for p, v in surv.items() if not v.get('is_oa') and not v.get('in_epmc')}
    tot_rows = sum(v.get('n_rows', 0) for v in surv.values())
    for name, d in (('open access', oa), ('in EuropePMC, not OA', epmc), ('closed', closed)):
        r = sum(v.get('n_rows', 0) for v in d.values())
        print('%-24s %5d papers  %6d rows (%.1f%% of rows)'
              % (name, len(d), r, 100.0 * r / tot_rows if tot_rows else 0))

    if not a.no_fetch:
        ft = os.path.join(a.outdir, 'fulltext')
        print('\nfetching full text into %s' % ft)
        got, skipped, failed = fetch_fulltext(surv, ft, a.pause)
        print('full text: %d downloaded/present, %d no PMC id, %d failed' % (got, skipped, failed))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
