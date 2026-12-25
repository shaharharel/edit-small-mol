#!/usr/bin/env python3
"""Assemble the version B worker package from the v2 corpus.

Version A's builder cannot be reused directly because it reads `expected_pairs.json` -- the
PDB-derived answer key -- for each paper's title and journal, and version B has no such key. That
absence matters in two ways worth stating plainly:

  THERE IS NOTHING TO LEAK. Version A's package had to be checked for answer-key material because
  an independent list of each paper's true pairs existed. Here it does not, so a worker's output
  cannot be compared against a key -- which is also why version A's calibration papers stay in the
  worker set: they remain the only papers where external and internal output can be compared.

  PAPER METADATA COMES FROM THE ACQUISITION SURVEY instead: EuropePMC returns title, journal, year
  and doi alongside the full text, so `survey.json` is the metadata source.

Everything else is identical to version A, deliberately: the same `prune`/`flatten`, the same
one-file-per-paper layout, the same contract and checker copied across, so a worker who has done
version A needs no retraining and the two corpora stay comparable.
"""
import argparse
import csv
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
from prepare_extraction_batches import flatten, prune          # noqa: E402

MIN_PAPER_BYTES = 15000
# copied verbatim from the version A package so the two jobs share one contract
COPY_FROM_V1 = ['START_HERE.md', 'CONTRACT.md', 'check_my_submission.py',
                'EXAMPLE_submission.json', 'EXAMPLE_paper.txt']


def load_text(v2, pmid, budget):
    """The JATS copy if we have one, else the PDF-derived text. -> (text, source)."""
    xp = os.path.join(v2, 'fulltext', '%s.xml' % pmid)
    if os.path.exists(xp):
        return prune(flatten(open(xp, errors='ignore').read()), budget), 'jats'
    tp = os.path.join(v2, 'oa_text', '%s.txt' % pmid)
    if os.path.exists(tp):
        return prune(open(tp, errors='ignore').read(), budget), 'pdf_text'
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v2', default=os.path.join(ROOT, 'data', 'source_papers_v2'))
    ap.add_argument('--v1-package',
                    default=os.path.expanduser('~/Downloads/covalentformer_labelling_task/'
                                               'sar_rationale_v1'))
    ap.add_argument('--out',
                    default=os.path.expanduser('~/Downloads/covalentformer_labelling_task/'
                                               'sar_rationale_v2'))
    ap.add_argument('--budget', type=int, default=4000000)
    ap.add_argument('--labelers-per-paper', type=int, default=2)
    ap.add_argument('--entry-counts', default=os.path.join(ROOT, 'data', 'source_papers',
                                                           'v2_entry_pmids.json'))
    a = ap.parse_args()

    survey = {}
    spath = os.path.join(a.v2, 'survey.json')
    if os.path.exists(spath):
        survey = json.load(open(spath))

    # how many structures each paper deposited: the only ranking signal we have, and a decent
    # proxy for how much SAR its text carries
    entries = {}
    if os.path.exists(a.entry_counts):
        store = json.load(open(a.entry_counts))
        for v in store.values():
            if v.get('pmid'):
                entries[v['pmid']] = entries.get(v['pmid'], 0) + 1

    pdir = os.path.join(a.out, 'papers')
    if os.path.exists(pdir):
        shutil.rmtree(pdir)
    os.makedirs(pdir)
    os.makedirs(os.path.join(a.out, 'submissions'), exist_ok=True)

    have = set()
    for sub, ext in (('fulltext', '.xml'), ('oa_text', '.txt')):
        d = os.path.join(a.v2, sub)
        if os.path.isdir(d):
            have |= {f[:-len(ext)] for f in os.listdir(d) if f.endswith(ext)}
    order = sorted(have, key=lambda p: -entries.get(p, 0))
    print('papers with text on disk: %d' % len(order))

    rows, skipped = [], []
    for pmid in order:
        txt, src = load_text(a.v2, pmid, a.budget)
        if not txt:
            skipped.append((pmid, 'no text'))
            continue
        m = survey.get(pmid, {})
        header = ('=' * 78 + '\n'
                  'PAPER %s\nJOURNAL: %s %s\nDOI: %s\nTITLE: %s\nTEXT SOURCE: %s\n'
                  % (pmid, m.get('journal'), m.get('year'), m.get('doi'), m.get('title'),
                     'publisher XML' if src == 'jats' else 'converted from the PDF')
                  + '=' * 78 + '\n\n')
        body = header + txt
        if len(body.encode()) < MIN_PAPER_BYTES:
            skipped.append((pmid, 'only %d bytes' % len(body.encode())))
            continue
        open(os.path.join(pdir, '%s.txt' % pmid), 'w').write(body)
        rows.append({'pmid': pmid, 'journal': (m.get('journal') or '')[:40],
                     'year': m.get('year'), 'doi': m.get('doi') or '',
                     'title': (m.get('title') or '')[:110],
                     'text_source': 'xml' if src == 'jats' else 'pdf',
                     'pdb_entries': entries.get(pmid, ''),
                     'labelers_wanted': a.labelers_per_paper})

    with open(os.path.join(a.out, 'ASSIGNMENTS.tsv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, delimiter='\t',
                           fieldnames=['pmid', 'journal', 'year', 'doi', 'title', 'text_source',
                                       'pdb_entries', 'labelers_wanted'])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    for f in COPY_FROM_V1:
        src = os.path.join(a.v1_package, f)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(a.out, f))
        else:
            print('  WARNING: %s not found in the version A package' % f)
    rp = os.path.join(a.out, 'submissions', 'README.txt')
    open(rp, 'w').write('Put your finished files here, named  <pmid>__<your_id>.json\n\n'
                        'Run the checker FROM THE TASK FOLDER:\n'
                        '    python check_my_submission.py submissions/<pmid>__<your_id>.json\n')

    total = sum(os.path.getsize(os.path.join(pdir, f)) for f in os.listdir(pdir))
    print('\npapers written        %d' % len(rows))
    print('skipped               %d' % len(skipped))
    print('total size            %.1f MB' % (total / 1e6))
    print('labelers per paper    %d  -> %d submissions'
          % (a.labelers_per_paper, len(rows) * a.labelers_per_paper))
    print('contract + checker copied from the version A package, so the two jobs share one spec')
    print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
