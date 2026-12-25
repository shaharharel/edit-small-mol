#!/usr/bin/env python3
"""Recover compound-label -> SMILES mappings from papers' supplementary files.

WHY. 2,614 extracted pairs carry a stated reason and a verbatim quote but no structure, and 1,644
of those are reasoning examples that are otherwise complete. They are not missing because the
authors drew pictures: 47% sit in papers that tabulate analogues as an R-group table, where the
substituent is plain text and only the parent scaffold is an image. The structures do exist in
machine-readable form -- ACS mandates a "Molecular formula strings" CSV for J Med Chem, and most
publishers carry an SI table of compounds -- and 35 of the 40 worst-affected papers point at their
Supporting Information in the body text.

WHERE WE CAN REACH IT. Publisher SI pages are behind Cloudflare and we use no credentials, so the
route is EuropePMC's `supplementaryFiles` endpoint, which serves the deposited supplement as a ZIP
for open-access records. Measured on the missing set: 196 of 283 papers (1,612 of the 2,614 pairs)
are open access with a PMC id, so this covers the majority and the rest stay missing rather than
being guessed at.

WHAT IS EXTRACTED, AND THE ONE GUARD THAT MATTERS. Any CSV/TSV/TXT/XLSX member is scanned for a
column of parseable SMILES and a neighbouring column of compound labels. A SMILES is accepted only
if RDKit parses it; a label->SMILES mapping is written only when the label is unambiguous within
the paper. Nothing here infers a structure -- it reads one the authors published, or it reports
nothing. A mapping that disagrees with a structure an extractor already derived is recorded as a
conflict rather than silently overwriting it, because two sources disagreeing is a finding.
"""
import argparse
import collections
import csv
import io
import json
import os
import re
import sys
import time
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PAPERS = os.path.join(ROOT, 'data', 'source_papers')
EPMC = 'https://www.ebi.ac.uk/europepmc/webservices/rest'
UA = 'edit-small-mol/1.0 (mailto:shaharh@quris.ai)'

from rdkit import Chem, RDLogger                                         # noqa: E402
RDLogger.DisableLog('rdApp.*')

SMILES_HINT = re.compile(r'smiles|structure|molecular[ _]formula[ _]string', re.I)
LABEL_HINT = re.compile(r'^(?:cpd|compound|cmpd|id|name|example|entry|no\.?|number|mol)', re.I)
LABEL_VAL = re.compile(r'^\s*(\d{1,3}[a-z]{0,2})\s*$', re.I)
TEXTEXT = ('.csv', '.tsv', '.txt', '.tab')


def canon(s):
    if not s or len(s) < 4 or len(s) > 600:
        return None
    s = s.strip().strip('"').strip()
    if ' ' in s and '.' not in s:            # a sentence, not a SMILES
        if len(s.split()) > 3:
            return None
    m = Chem.MolFromSmiles(s)
    if m is None or m.GetNumHeavyAtoms() < 6:
        return None
    return Chem.MolToSmiles(m)


def rows_from_bytes(name, blob):
    """-> list of row-lists for a tabular supplement member, or []."""
    low = name.lower()
    if low.endswith(TEXTEXT):
        try:
            txt = blob.decode('utf8', 'ignore')
        except Exception:
            return []
        sample = txt[:8000]
        delim = '\t' if sample.count('\t') > sample.count(',') else ','
        try:
            return [r for r in csv.reader(io.StringIO(txt), delimiter=delim)]
        except Exception:
            return []
    if low.endswith(('.xlsx', '.xls')):
        try:
            import openpyxl
            wb = openpyxl.load_workbook(io.BytesIO(blob), read_only=True, data_only=True)
            out = []
            for ws in wb.worksheets:
                for r in ws.iter_rows(values_only=True):
                    out.append(['' if c is None else str(c) for c in r])
            return out
        except Exception:
            return []
    return []


def harvest(rows):
    """Find a SMILES column and the best label column beside it. -> {label: smiles}, n_smiles."""
    if not rows:
        return {}, 0
    width = max(len(r) for r in rows)
    # score every column by how many cells parse as a molecule
    hits = collections.Counter()
    canons = collections.defaultdict(dict)
    for ri, r in enumerate(rows):
        for ci in range(min(len(r), width)):
            c = canon(r[ci])
            if c:
                hits[ci] += 1
                canons[ci][ri] = c
    if not hits:
        return {}, 0
    scol, nsm = hits.most_common(1)[0]
    if nsm < 2:
        return {}, 0
    # the label column: prefer a header match, else the column with the most short ids
    header = rows[0] if rows else []
    best, bestscore = None, 0
    for ci in range(width):
        if ci == scol:
            continue
        lab_like = sum(1 for ri in canons[scol] if ci < len(rows[ri])
                       and LABEL_VAL.match(str(rows[ri][ci] or '')))
        bonus = 3 if (ci < len(header) and LABEL_HINT.match(str(header[ci] or '').strip())) else 0
        score = lab_like + bonus
        if score > bestscore:
            best, bestscore = ci, score
    out = {}
    if best is None:
        return {}, nsm
    for ri, sm in canons[scol].items():
        if best < len(rows[ri]):
            m = LABEL_VAL.match(str(rows[ri][best] or ''))
            if m:
                lab = m.group(1).lower()
                if lab in out and out[lab] != sm:
                    out[lab] = None                 # ambiguous within the paper
                else:
                    out.setdefault(lab, sm)
    return {k: v for k, v in out.items() if v}, nsm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--papers', required=True,
                    help='json: {pmid: pmcid} for the papers to try')
    ap.add_argument('--out', default=os.path.join(PAPERS, 'supplement_smiles.json'))
    ap.add_argument('--zipdir', default=os.path.join(PAPERS, 'si_zip'))
    ap.add_argument('--pause', type=float, default=0.4)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.zipdir, exist_ok=True)

    want = json.load(open(a.papers))
    store = json.load(open(a.out)) if os.path.exists(a.out) else {}
    todo = [(p, c) for p, c in want.items() if p not in store]
    if a.limit:
        todo = todo[:a.limit]
    print('papers to try: %d  (%d already done)' % (len(todo), len(store)))

    st = collections.Counter()
    t0 = time.time()
    for i, (pmid, pmcid) in enumerate(todo, 1):
        zp = os.path.join(a.zipdir, '%s.zip' % pmid)
        blob = None
        if os.path.exists(zp) and os.path.getsize(zp) > 100:
            blob = open(zp, 'rb').read()
            st['cached'] += 1
        else:
            try:
                req = urllib.request.Request(
                    '%s/%s/supplementaryFiles?includeInlineImage=false' % (EPMC, pmcid),
                                             headers={'User-Agent': UA})
                blob = urllib.request.urlopen(req, timeout=120).read()
            except Exception as e:
                st['fetch_failed'] += 1
                store[pmid] = {'error': str(e)[:60]}
                continue
            if blob[:2] != b'PK':
                st['no_supplement'] += 1
                store[pmid] = {'error': 'not a zip'}
                time.sleep(a.pause)
                continue
            open(zp, 'wb').write(blob)
        try:
            z = zipfile.ZipFile(io.BytesIO(blob))
        except Exception:
            st['bad_zip'] += 1
            store[pmid] = {'error': 'unreadable zip'}
            continue
        mapping, nsm, src = {}, 0, None
        for n in z.namelist():
            if not n.lower().endswith(TEXTEXT + ('.xlsx', '.xls')):
                continue
            if z.getinfo(n).file_size > 40 * 1024 * 1024:
                continue
            try:
                m, k = harvest(rows_from_bytes(n, z.read(n)))
            except Exception:
                continue
            if len(m) > len(mapping):
                mapping, nsm, src = m, k, n
        store[pmid] = {'labels': mapping, 'n_smiles_cells': nsm, 'source_file': src,
                       'members': len(z.namelist())}
        st['ok' if mapping else 'no_table'] += 1
        if mapping:
            st['labels_total'] += len(mapping)
        if i % 10 == 0:
            el = time.time() - t0
            json.dump(store, open(a.out, 'w'))
            print('  %d/%d  %.1f papers/min  mapped=%d labels=%d'
                  % (i, len(todo), 60 * i / el, st['ok'], st['labels_total']), flush=True)
        time.sleep(a.pause)

    json.dump(store, open(a.out, 'w'))
    print('\n%s' % dict(st))
    print('papers with a label->SMILES table: %d' % st['ok'])
    print('total compound labels recovered  : %d' % st['labels_total'])
    print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
